# Multimodal Camera-Only Stress Detection: Research Reference & Architecture Guide

This document is the technical and architectural reference for our **Multimodal Camera-Only Stress Detection System**, which combines **self-supervised & affective facial stress modeling** with **prebuilt, zero-training physiological extraction (`open-rppg`)** across three live signals: **Facial Affect/Stress**, **Heart Beat (BPM)**, and **Blood Volume Pulse (BVP / HRV)**.

---

## Table of Contents
1. [Core Architectural Philosophy](#1-core-architectural-philosophy)
   - [Why Not Train Everything End-to-End on Stress Labels?](#why-not-train-everything-end-to-end-on-stress-labels)
   - [The 3-Tier Facial Representation Ladder](#the-3-tier-facial-representation-ladder)
   - [Why Replace Trained HR/BVP Heads with `open-rppg`?](#why-replace-trained-hrbvp-heads-with-open-rppg)
2. [Phase 1: Unsupervised Self-Supervised Pretraining (SimCLR)](#2-phase-1-unsupervised-self-supervised-pretraining-simclr)
3. [Phase 2: Supervised Affective Transfer Learning (RAF-DB)](#3-phase-2-supervised-affective-transfer-learning-raf-db)
4. [Phase 3: Facial Temporal Stress Sequence Modeling (UBFC Protocol)](#4-phase-3-facial-temporal-stress-sequence-modeling-ubfc-protocol)
5. [Phase 4: Prebuilt `open-rppg` Physiology & 3-Input Stress Fusion (`StressFusionEngine`)](#5-phase-4-prebuilt-open-rppg-physiology--3-input-stress-fusion-stressfusionengine)
6. [Updated & Removed Files Summary](#6-updated--removed-files-summary)
7. [Verified Results Summary](#7-verified-results-summary)
8. [Research Methodology & Technical FAQ](#8-research-methodology--technical-faq)

---

## 1. Core Architectural Philosophy

### Why Not Train Everything End-to-End on Stress Labels?
Collecting labeled video datasets where every second of footage is clinically tagged with stress is difficult and prone to small-sample overfitting:
1. **Identity Overfitting:** Training a CNN from scratch on 32–42 people causes the network to memorize subjects' lighting, skin tone, and background instead of stress cues.
2. **Feature Collapse:** Without prior facial anatomy knowledge, early convolutional layers fail to capture subtle micro-expressions.

### The 3-Tier Facial Representation Ladder
To avoid overfitting on small stress datasets, the facial branch is built in three progressive stages:

```text
[Tier 1: Face Geometry]       Phase 1 (SimCLR): Unsupervised pretraining on 16,719 raw UBFC frames.
                                                Learns eye contours, nose, mouth, and lighting invariants.
                                       │
                                       ▼
[Tier 2: Affective Dynamics]   Phase 2 (RAF-DB): Supervised transfer on 7 basic emotions (71.84% test acc).
                                                Adapts EfficientNet-B0 to facial Action Units & tension cues.
                                       │
                                       ▼
[Tier 3: Temporal Stress]      Phase 3 (UBFC):   Bidirectional GRU + Attention on 6 FPS 10-frame sequences.
                                                Models onset, duration, and recovery of facial stress.
```

### Why Replace Trained HR/BVP Heads with `open-rppg`?
Previously, the Phase 3 `TemporalStressGRU` included multi-task regression heads (`hr_head` and `bvp_head`) trained on the 32 UBFC training subjects (`6.46 BPM` MAE, `r = 0.6168` on unseen subjects 38–42). Because 32 subjects is small for generalizable heart rate and BVP waveform regression across varied webcams and lighting:
* Those legacy trained `hr_head` and `bvp_head` components—and their generated evaluation plots (`bvp_sample_waveform.png`, `hr_prediction_scatter.png`)—were **removed** from the codebase.
* The trained facial stress weights in `models_checkpoints/best_temporal_stress_model.pth` were **kept completely untouched** (loaded with `strict=False` so only `gru`, `attention`, and `classifier` are used).
* Heart Beat (**HR in BPM**) and **BVP / HRV** are now extracted without any training using the prebuilt **`open-rppg`** toolbox (`FacePhys.rlap`), and fused with the facial stress + emotion signal in **`StressFusionEngine`** ([`inference/stress_fusion.py`](inference/stress_fusion.py)).

*(Note on terminology: **BVP** is Blood Volume Pulse—an optical pulse wave measured in relative amplitude from facial skin color changes—and **not** clinical Blood Pressure (BP in mmHg), which requires cuff calibration or specialized hardware.)*

---

## 2. Phase 1: Unsupervised Self-Supervised Pretraining (SimCLR)

### Goal
Teach the `EfficientNetEncoder` (EfficientNet-B0, `models/efficientnet_encoder.py`) general human facial geometry and illumination invariants **without human labels** (`training/train_simclr.py`).

### Pipeline Implementation
1. **Dataset & Extraction (`preprocessing/extract_ubfc_faces.py`):**
   * Raw videos across 42 UBFC subjects were sampled at **6 FPS** using FFmpeg and cropped/scaled to **`224×224`**, yielding **16,719 aligned facial frames**.
2. **Positive-Pair Augmentation (`datasets/simclr_dataset.py`):**
   * Random resized crop (`0.85–1.0`), horizontal flip (`p = 0.5`), color jitter (brightness/contrast/saturation `±0.2`, hue `±0.1`), and Gaussian blur (`σ ∈ [0.1, 2.0]`).
3. **Architecture & Loss (`models/simclr_model.py`):**
   * **Base Encoder $f(\cdot)$:** EfficientNet-B0 (`1,280`-d embedding).
   * **Projection Head $g(\cdot)$:** MLP (`1280 -> 512 -> 128`) trained with NT-Xent loss ($\tau = 0.07$):
     $$\mathcal{L}_{i,j} = -\log \frac{\exp(\text{sim}(z_i, z_j) / \tau)}{\sum_{k=1}^{2N} \mathbb{I}_{[k \neq i]} \exp(\text{sim}(z_i, z_k) / \tau)}$$
4. **Logged Results (`logs/simclr_training_history.csv`):**
   * Train loss decreased from **0.6865 $\to$ 0.1995**; validation loss dropped from **0.6108 $\to$ 0.1961**.

---

## 3. Phase 2: Supervised Affective Transfer Learning (RAF-DB)

### Goal
Adapt the SimCLR-pretrained encoder into an **Affective Feature Extractor** sensitive to facial muscle activations across 7 basic emotions (`training/train_rafdb_transfer.py`, `datasets/rafdb_dataset.py`, `models/emotion_classifier.py`).

### Methodological Rule: Emotion $\neq$ Stress
* Emotion labels (e.g., Fear, Anger, Sadness, Happiness) are **not** equated 1-to-1 with clinical stress labels.
* Instead, RAF-DB teaches the convolutional backbone fine-grained sensitivity to facial Action Units (brow lowering, lid tightening, lip tension) while also providing a 7-class `EmotionClassifier` head used as an auxiliary cue in the live fusion layer.

### Class Imbalance & Progressive Unfreezing
* RAF-DB is imbalanced (Happiness: 4,772 vs. Fear: 281 training images). We applied square-root smoothed inverse class-frequency weights:
  $$w_c = \left(\frac{N}{7 \cdot N_c}\right)^{0.5}$$
* Progressive unfreezing across Stage A (frozen backbone: `55.44%`), Stage B (`56.49%`), Stage B+ (`69.59%`), and Stage C (top 3 blocks unfrozen, refined LR) reached **71.84% Test Accuracy** on 3,068 held-out test faces (`logs/rafdb_transfer_history.csv`, `results/raf_db/rafdb_training_curves.png`).
* The checkpoint is stored as three split chunks (`models_checkpoints/best_rafdb_affective_model.pth.part00`–`part02`) and automatically reassembled at runtime.

---

## 4. Phase 3: Facial Temporal Stress Sequence Modeling (UBFC Protocol)

### Goal
Model temporal micro-expression and facial dynamics across continuous frame windows to predict **Calm Baseline (`0`)** vs. **Acute Cognitive Stress (`1`)** (`models/temporal_model.py`, `datasets/temporal_dataset.py`, `training/train_temporal.py`).

### Formulation
1. **Sliding Temporal Window:**
   Video sampled at **6 FPS** is partitioned into windows of length $W = 10$ frames ($\approx 1.67\text{ s}$):
   $$\mathbf{X}_t = [F_t, F_{t+1}, \dots, F_{t+9}] \in \mathbb{R}^{10 \times 3 \times 224 \times 224}$$
2. **Affective Feature Sequence:**
   Each frame passes through the frozen Phase 2 `EfficientNetEncoder` to produce $\mathbf{Z}_t \in \mathbb{R}^{10 \times 1280}$.
3. **Bidirectional GRU + Temporal Attention (`TemporalStressGRU`):**
   $$\vec{h}_t = \text{GRU}_{\text{fwd}}(f_t, \vec{h}_{t-1}), \quad \overleftarrow{h}_t = \text{GRU}_{\text{bwd}}(f_t, \overleftarrow{h}_{t+1}), \quad h_t = [\vec{h}_t \,\|\, \overleftarrow{h}_t]$$
   $$e_t = v^\top \tanh(W_a h_t + b_a), \quad \alpha_t = \frac{\exp(e_t)}{\sum_{k=1}^W \exp(e_k)}, \quad c = \sum_{t=1}^W \alpha_t h_t$$
   $$\hat{y}_{\text{facial}} = \text{softmax}(W_c c + b_c)$$
   *(Note: `models/temporal_model.py` also defines a `TwoStreamTemporalStressGRU` variant; the saved checkpoint `best_temporal_stress_model.pth` uses single-stream `TemporalStressGRU` with `hidden_dim=64`.)*
4. **UBFC Ground Truth Protocol & Subject Split:**
   * **$t \le 30\text{ s}$:** Resting baseline $\to$ Label `0` (**Calm**).
   * **$t > 30\text{ s}$:** Time-pressured mental arithmetic test $\to$ Label `1` (**Stress**).
   * **Train:** Subjects 1–32 | **Validation:** Subjects 33–37 | **Test:** Subjects 38–42 (508 windows, unseen people).
5. **Step 22 Moving-Average Smoothing ($K = 3$):**
   $$\hat{p}_t = \frac{1}{K} \sum_{i=0}^{K-1} p_{t-i}$$
   Saved comparison plot: `results/temporal/temporal_smoothing_comparison.png`.
6. **Held-Out Facial Stress Evaluation (`evaluation/evaluate_temporal.py`, `results/temporal/temporal_evaluation_summary.json`):**
   * Operating Threshold $\tau = 0.60$: **60.43% Accuracy**, **82.64% Recall (Sensitivity)**, **61.18% Precision**, **70.31% F1-Score**, **31.36% Specificity**, **57.43% ROC-AUC**.
   * Notice the low resting specificity (`31.36%`), which is why raw facial predictions fire high on live resting webcam faces unless calibrated and fused with real physiological signals.

---

## 5. Phase 4: Prebuilt `open-rppg` Physiology & 3-Input Stress Fusion (`StressFusionEngine`)

Implemented in [`inference/predict_realtime.py`](inference/predict_realtime.py) and [`inference/stress_fusion.py`](inference/stress_fusion.py).

### 1. Facial Pipeline Synchronization (6 FPS Sampling)
* Live webcams capture at ~30 FPS. Pushing every frame into `feature_buffer` (`maxlen=10`) would compress the BiGRU window to `0.33 s` instead of the `1.67 s` window it was trained on.
* `RealtimeTemporalStressPipeline.process_frame` now pushes embeddings into `feature_buffer` every **`1/6.0` seconds (`6 FPS`)**, while running single-frame `EmotionClassifier` and feeding `open-rppg` at full live FPS.

### 2. Zero-Training Heart Beat & BVP Extraction (`open-rppg`)
* Every incoming RGB frame is passed to `rppg.Model("FacePhys.rlap").update_frame(frame_rgb, ts=t0)`.
* Every `0.5 s`:
  * **Heart Rate & SQI:** Queried via `rppg_model.hr(start=-15, end=None, return_hrv=False)` so HeartPy spline failures cannot wipe out `hr` and `SQI`.
  * **Robust HR Spike Filter (`_update_hr_robust`):** Maintains a 10-sample rolling **median** (`45–165 BPM` bounds) and rejects `2×` harmonic jumps (e.g., `130–140 BPM` spikes when resting at `~68–70 BPM`) as well as noisy jumps `> 18 BPM` when `SQI < 0.60`.
  * **BVP & HRV (`RMSSD`, `SDNN`, `LF/HF`):** Uses `open-rppg` HRV when `SQI > 0.50`; otherwise `_estimate_hrv_from_bvp` upsamples the last 15s of `bvp_wave` to `120 Hz` via `CubicSpline` and detects peaks (`find_peaks`, `0.46 s` minimum distance, `0.45` prominence, `420–1400 ms` IBIs) once `>= 4` seconds of BVP data are buffered.

### 3. 3-Input Decision Fusion (`StressFusionEngine`)
`StressFusionEngine.fuse(...)` maps each active modality into `[0.0, 1.0]`:
1. **Calibrated Facial Score (`34%` nominal weight):**
   $$\text{facial}_{\text{cal}} = \text{clip}\!\left(0.75 \cdot \left(\text{clip}\!\left(\frac{p_{\text{raw}} - 0.50}{0.50}, 0, 1\right)\right)^{1.6} + m_{\text{emotion}} \cdot c_{\text{emotion}},\; 0,\; 1\right)$$
   where $m_{\text{emotion}}$ is `+0.25` (Fear), `+0.20` (Anger), `+0.15` (Disgust), `+0.10` (Sadness), `0.00` (Surprise), `-0.22` (Neutral), `-0.30` (Happiness).
2. **Heart Beat Score (`33%` nominal weight):**
   $$\text{hr}_{\text{score}} = \text{clip}\!\left(\frac{\text{HR}_{\text{bpm}} - 82.0}{112.0 - 82.0},\; 0,\; 1\right)$$
3. **BVP / HRV Score (`33%` nominal weight):**
   * Uses `RMSSD` (`45 ms` calm $\to$ `15 ms` stress), `LF/HF` (`1.0` $\to$ `3.0`), and `SDNN` fallback when `SQI >= 0.15`.
   * Caps low-`RMSSD` / low-`SDNN` penalties at `0.20` when `HR < 88 BPM`, preventing steady 30 Hz resting pulses with small beat-to-beat jitter from reading as stress.
4. **Calm-Physiology Guard & Final Verdict:**
   * Weights are scaled by signal quality (`SQI`) and normalized dynamically over active signals (`1/3`, `2/3`, or `3/3`).
   * **Physiological confirmation guard:** If Heart Beat is calm (`hr_score < 0.20`, `< ~88 BPM`) and BVP/HRV is calm (`< 0.35`), the fused score is capped at `0.45` (`NOT STRESSED`) so facial false positives alone cannot trigger a false alarm.
   * Smoothed over $K=3$ updates; **`STRESSED`** if `combined_score >= 0.55`, else **`NOT STRESSED`**.

---

## 6. Updated & Removed Files Summary

| Action | File(s) | Reason |
| :--- | :--- | :--- |
| **Deleted** | `results/temporal/bvp_sample_waveform.png`, `results/temporal/hr_prediction_scatter.png` | Legacy plots from the removed trained `hr_head` and `bvp_head`. |
| **Cleaned** | `models/temporal_model.py`, `datasets/temporal_dataset.py`, `training/train_temporal.py`, `evaluation/evaluate_temporal.py`, `results/temporal/temporal_evaluation_summary.json` | Removed older small-data trained HR/BVP heads, targets, and losses while keeping the facial stress architecture and `best_temporal_stress_model.pth` intact. |
| **Added** | `inference/stress_fusion.py` | Zero-training 3-input `StressFusionEngine` (Facial + HB + BVP/HRV). |
| **Updated** | `inference/predict_realtime.py`, `README.md`, `explanation.md` | Integrated `open-rppg` (`FacePhys.rlap`), 6 FPS facial buffer sampling, robust HR/BVP extraction, and the 3-signal HUD (`STRESSED` / `NOT STRESSED`). |

---

## 7. Verified Results Summary

| Component | Data / Method | Verified Metrics / Behavior |
| :--- | :--- | :--- |
| **Phase 1: SimCLR** | 16,719 UBFC face frames | Train Loss `0.6865 -> 0.1995`, Val Loss `0.6108 -> 0.1961` |
| **Phase 2: RAF-DB** | 12,271 train / 3,068 test faces | **71.84% Test Accuracy** across 7 emotions |
| **Phase 3: Facial BiGRU** | UBFC Subjects 38–42 (508 windows) | **82.64% Stress Recall**, **70.31% F1**, **60.43% Acc**, **31.36% Spec** ($\tau=0.60$) |
| **Phase 4: `open-rppg` + Fusion** | Live webcam (`FacePhys.rlap` + `StressFusionEngine`) | Extracts `HR` (BPM), `BVP`, `SQI`, `RMSSD`/`SDNN`/`LF/HF`; outputs `STRESSED` / `NOT STRESSED` (`3/3 SIGNALS`) |

---

## 8. Research Methodology & Technical FAQ

### Q1: What is the core architecture of this project?
> **Answer:** It combines a 3-tier deep facial stress pipeline (SimCLR self-supervised pretraining $\to$ RAF-DB emotion transfer $\to$ Bidirectional GRU + Temporal Attention on 6 FPS windows) with **zero-training `open-rppg` physiological extraction** (Heart Beat + BVP/HRV), fused via **`StressFusionEngine`** into a calibrated `STRESSED` vs. `NOT STRESSED` decision.

### Q2: Why did you replace the trained HR and BVP heads with `open-rppg`?
> **Answer:** The earlier multi-task HR and BVP heads were trained on only 32 UBFC subjects, yielding `6.46 BPM` MAE and limited generalization across different webcams and lighting. Replacing them with `open-rppg` (`FacePhys.rlap`) provides prebuilt, calibrated pulse and HRV extraction without needing more physiological training data, while keeping the trained facial stress weights intact.

### Q3: Why does the system use BVP / HRV instead of Blood Pressure (BP)?
> **Answer:** Blood Pressure (Systolic/Diastolic mmHg) measures arterial wall pressure and cannot be accurately obtained from a standard webcam without cuff calibration or proprietary medical SDKs. Blood Volume Pulse (BVP) is the optical pulse wave captured via facial rPPG, from which Heart Rate (BPM) and Heart Rate Variability (`RMSSD`, `SDNN`, `LF/HF`) are directly derived.

### Q4: Why is emotion NOT equivalent to stress, and how is it used here?
> **Answer:** Emotion is a short-term affective expression, whereas stress is an autonomic cognitive/physiological state. In Phase 2, RAF-DB trains the backbone to detect subtle facial muscle movements (Action Units). At inference time, the detected emotion also modulates the calibrated facial stress score (`Neutral`/`Happiness` reduce resting false alarms; `Fear`/`Anger`/`Disgust`/`Sadness` reinforce stress).

### Q5: How did you handle raw facial false positives (`90%+` on resting faces)?
> **Answer:** Two fixes solved this without retraining: (1) sampling `feature_buffer` at **6 FPS** instead of 30 FPS so the 10-frame BiGRU window matches the `1.67 s` training cadence, and (2) calibrating `facial_stress_prob` with a `0.50` deadzone, emotion modulation, and a physiological confirmation guard in `StressFusionEngine` so calm HR (`< 88 BPM`) + calm BVP/HRV cap the combined score below the `0.55` stress threshold.

### Q6: Why did `open-rppg` occasionally show `100+ BPM` on a calm user, and how was that fixed?
> **Answer:** Welch FFT `argmax` over `30–180 BPM` can occasionally lock onto a **2× harmonic** (`~130–140 BPM` for a `~65–70 BPM` pulse) or brief motion noise. `_update_hr_robust` uses a 10-sample rolling **median** and rejects `2×` harmonic jumps and low-SQI (`< 0.60`) jumps exceeding `18 BPM`.

### Q7: Why didn't `3/3 SIGNALS` activate when `SQI` was below `0.50`, and how was that fixed?
> **Answer:** `open-rppg`'s `hr(return_hrv=True)` only computes HRV when `SQI > 0.50` and its internal HeartPy spline succeeds. We now query `hr(..., return_hrv=False)` first so HR and SQI are never lost, and compute fallback `RMSSD` and `SDNN` from the `open-rppg` `bvp` waveform (`120 Hz` `CubicSpline` upsampling + `find_peaks`) whenever `>= 4` seconds of pulse data are buffered and `SQI >= 0.15`.

### Q8: How did you solve class imbalance in RAF-DB?
> **Answer:** RAF-DB has 4,772 Happiness images vs. 281 Fear images. Using square-root smoothed inverse class-frequency weights ($w_c = (N / (7 \cdot N_c))^{0.5}$) boosted rare tension cues without destabilizing majority classes, improving test accuracy to **71.84%**.

### Q9: Why use a Bidirectional GRU with Temporal Attention instead of a 3D CNN?
> **Answer:** A 2-layer BiGRU over pre-extracted `1,280`-d features has far fewer parameters than 3D CNNs, captures both expression onset and relaxation across the 10-frame window, and uses `TemporalAttention` weights $\alpha_t$ to focus on the specific frames containing micro-expressions.

### Q10: How does the system prevent test leakage during facial stress evaluation?
> **Answer:** Phase 3 uses a strict **Subject-Independent Split**: Train on Subjects 1–32, Validate on Subjects 33–37, and Test on Subjects 38–42 (completely unseen individuals).

### Q11: What are the current limitations?
> **Answer:**
> 1. **Lighting & Motion:** `open-rppg` needs steady indoor lighting and ~3–5 seconds of minimal head movement to lock onto the BVP pulse (`SQI >= 0.15`).
> 2. **Occlusion & Extreme Pose:** Masks, sunglasses, or yaw angles $> 45^\circ$ degrade both facial Action Unit extraction and skin rPPG signal quality.
> 3. **No Clinical BP:** Outputs Heart Beat (BPM) and BVP/HRV, not mmHg Blood Pressure.
