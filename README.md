# Multimodal Camera-Only Stress Detection: Facial Affect, Heart Beat & BVP/HRV Fusion

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Backbone-EfficientNet--B0-brightgreen.svg)](https://pytorch.org/vision/stable/models.html)
[![Temporal](https://img.shields.io/badge/Temporal-Bidirectional%20GRU%20%2B%20Attention-orange.svg)]()
[![rPPG](https://img.shields.io/badge/Physiology-open--rppg%20(FacePhys.rlap)-teal.svg)](https://github.com/KegangWangCCNU/open-rppg)

A contact-free, webcam-only **multimodal stress detection pipeline** that fuses **three independent signals** extracted from live facial video—without requiring wearable sensors or blood-pressure cuffs:

1. **Facial Emotion & Temporal Facial Stress** — Self-supervised `EfficientNet-B0` (SimCLR on UBFC-rPPG) $\to$ 7-class affective transfer learning (RAF-DB) $\to$ Bidirectional GRU + Temporal Attention (`best_temporal_stress_model.pth`).
2. **Heart Beat (HR in BPM)** — Zero-training remote photoplethysmography (`open-rppg`, `FacePhys.rlap`) with 10-sample rolling-median filtering and 2× harmonic spike rejection.
3. **Blood Volume Pulse (BVP) & HRV (`RMSSD` / `SDNN` / `LF/HF`)** — Extracted from the `open-rppg` BVP waveform (with `CubicSpline` + `find_peaks` fallback when signal quality `SQI` is moderate) and combined via **`StressFusionEngine`** into a calibrated **`STRESSED`** vs **`NOT STRESSED`** verdict.

---

## 📌 Architecture & How It Is Made

```text
                        [Live Webcam / Facial Video Frames]
                                         │
          ┌──────────────────────────────┴──────────────────────────────┐
          ▼                                                             ▼
[MediaPipe BlazeFace Crop (224x224)]                     [open-rppg (FacePhys.rlap, Zero-Training)]
          │                                                             │
          ▼  Phase 1+2: EfficientNet-B0 (SimCLR -> RAF-DB)              ├──► Heart Beat (BPM) + Rolling Median Filter
  1,280-d Affective Vectors + 7-Class Emotion                           └──► BVP Pulse Wave -> HRV (RMSSD, SDNN, LF/HF) + SQI
          │                                                             │
          ├──► Frame Emotion & Confidence                               │
          │                                                             │
          ▼  Phase 3: 6 FPS Buffer (W=10) -> BiGRU + Attention          │
  Facial Temporal Stress Prob (best_temporal_stress_model.pth)          │
          │                                                             │
          └──────────────────────────────┬──────────────────────────────┘
                                         ▼
              [StressFusionEngine (inference/stress_fusion.py)]
       • Calibrated Facial Score (34%) + Emotion Modulation
       • Heart Beat Arousal Score (33%) + Physiological Guard
       • BVP / HRV Sympathetic Score (33%) + SQI Quality Scaling
                                         │
                                         ▼
            [Phase 4: Real-Time HUD (inference/predict_realtime.py)]
        RESULT: STRESSED / NOT STRESSED | 3/3 Signals | Live BVP Pulse Box
```

---

## 🛠️ What Has Been Done

### 1. Phase 1 — Self-Supervised Visual Pre-Training (SimCLR on UBFC-rPPG)
* Trained `EfficientNetEncoder` (EfficientNet-B0, `1,280`-d embedding) with NT-Xent contrastive loss ($\tau = 0.07$) on 16,719 unlabeled UBFC facial video frames (`224×224`, 6 FPS) to learn facial geometry, lighting invariance, and pose stability.
* Train loss dropped from **0.6865 $\to$ 0.1995**; validation loss dropped from **0.6108 $\to$ 0.1961**.

### 2. Phase 2 — Supervised Affective Transfer Learning (RAF-DB 7-Class Emotions)
* Fine-tuned the top 3 stages of `EfficientNetEncoder` + `EmotionClassifier` (`1280 -> 256 -> 7`) across 7 emotions (*Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral*) using square-root smoothed inverse class-frequency weights.
* Reached **71.84% Test Accuracy** (3,068 held-out test faces). Weights are stored as auto-reassembling chunks (`best_rafdb_affective_model.pth.part00`–`part02`).

### 3. Phase 3 — Facial Temporal Stress Modeling (UBFC-rPPG)
* **Protocol:** First 30 seconds ($t \le 30\text{s}$ at 6 FPS, resting baseline) = **`0` (Calm)**; after 30 seconds (time-pressured mental arithmetic task) = **`1` (Stress)**.
* **Subject-Independent Split:** Train: Subjects 1–32 | Validation: Subjects 33–37 | Held-Out Test: Subjects 38–42 (508 windows).
* **Architecture:** 2-layer Bidirectional GRU + `TemporalAttention` over 10-frame (`~1.67 s`) sequences of `1,280`-d vectors, plus Step 22 moving-average smoothing ($K=3$).
* **Held-Out Test Metrics (`tau = 0.60`, from `results/temporal/temporal_evaluation_summary.json`):**
  * **Stress Recall (Sensitivity):** **82.64%**
  * **F1-Score:** **70.31%**
  * **Precision:** **61.18%**
  * **Accuracy:** **60.43%** | **Specificity:** **31.36%** | **ROC-AUC:** **57.43%**

### 4. Replacement of Legacy Trained HR/BVP Heads with `open-rppg` & 3-Input Fusion
Because the original multi-task `hr_head` and `bvp_head` were trained on a small dataset (32 UBFC training subjects), they were removed from the codebase and replaced with **prebuilt, zero-training physiological extraction + multimodal fusion** while keeping the trained facial stress weights untouched:
* **Removed Legacy Trained HB/BVP Artifacts & Code:**
  * Deleted `results/temporal/bvp_sample_waveform.png` and `results/temporal/hr_prediction_scatter.png`.
  * Cleaned `hr_head`, `bvp_head`, and HR/BVP multi-task targets/losses out of `models/temporal_model.py`, `datasets/temporal_dataset.py`, `training/train_temporal.py`, `evaluation/evaluate_temporal.py`, and `results/temporal/temporal_evaluation_summary.json` (`best_temporal_stress_model.pth` is retained for its facial stress weights and loaded with `strict=False`).
* **Added `open-rppg` (`FacePhys.rlap`) in `inference/predict_realtime.py`:**
  * Extracts live **Heart Rate (BPM)**, **BVP pulse waveform**, **SQI**, and **HRV** (`rmssd`, `sdnn`, `LF/HF`) without training.
  * Queries `hr(..., return_hrv=False)` first so HRV spline failures never drop HR/SQI, and computes fallback `RMSSD` / `SDNN` via `CubicSpline` (`120 Hz` upsampling) + `find_peaks` (`0.46s` min spacing, `0.45` prominence) when `SQI` is between `0.15` and `0.50`.
  * Uses a **10-sample rolling median HR filter** (`_update_hr_robust`) to reject `2×` harmonic jumps (`~130–140 BPM`) and noisy low-SQI spikes.
  * Feeds the BiGRU `feature_buffer` at **6 FPS** (`1/6.0 s` interval) to match Phase 3 training cadence.
* **Added Zero-Training 3-Input `StressFusionEngine` (`inference/stress_fusion.py`):**
  * Fuses **34% Calibrated Facial Stress/Emotion + 33% Heart Beat (BPM) + 33% BVP/HRV** (with dynamic fallback while `open-rppg` buffers the first ~2–5 seconds).
  * Applies emotion modulation (`Neutral`/`Happiness` suppress false positives; `Fear`/`Anger`/`Disgust`/`Sadness` reinforce stress) and a **calm-physiology confirmation guard** (caps the combined score at `0.45` / `NOT STRESSED` when HR `< ~88 BPM` and BVP/HRV is calm).

---

## 📁 Repository Structure

```text
├── config.py                                      # Central hyperparameters, paths, and subject splits
├── datasets/
│   ├── simclr_dataset.py                          # Positive-pair augmentation pipeline for SimCLR
│   ├── rafdb_dataset.py                           # 7-Class RAF-DB dataset loader
│   └── temporal_dataset.py                        # Sliding temporal window dataset for UBFC facial stress
├── models/
│   ├── efficientnet_encoder.py                    # EfficientNet-B0 visual backbone (1,280-d features)
│   ├── simclr_model.py                            # Self-supervised encoder + MLP projection head
│   ├── emotion_classifier.py                      # 7-Class emotion classifier head
│   └── temporal_model.py                          # Bidirectional GRU + Temporal Attention facial stress model
├── preprocessing/
│   ├── extract_ubfc_faces.py                      # FFmpeg face crop extraction (6 FPS, 224x224)
│   ├── mediapipe_face_detector.py                 # MediaPipe BlazeFace face detector & tracker
│   ├── face_detection.py / face_alignment.py / augmentation.py / preprocessing.py
├── training/
│   ├── train_simclr.py                            # Phase 1: Self-supervised pretraining
│   ├── train_rafdb_transfer.py                    # Phase 2: Affective transfer learning
│   └── train_temporal.py                          # Phase 3: Recurrent facial stress training
├── evaluation/
│   ├── evaluate_rafdb.py                          # Phase 2 emotion evaluation
│   └── evaluate_temporal.py                       # Phase 3 confusion matrix & threshold sweep
├── inference/
│   ├── stress_fusion.py                           # Zero-training 3-input multimodal fusion engine
│   └── predict_realtime.py                        # Phase 4 live webcam HUD (Facial + open-rppg + Fusion)
├── models_checkpoints/
│   ├── best_rafdb_affective_model.pth.part00..02  # Phase 2 Affective Emotion model chunks (auto-reassembled)
│   ├── best_temporal_stress_model.pth             # Phase 3 Facial Temporal Stress BiGRU checkpoint
│   └── blaze_face_short_range.tflite              # MediaPipe BlazeFace detector model
├── logs/
│   ├── simclr_training_history.csv                # Phase 1 training log
│   └── rafdb_transfer_history.csv                 # Phase 2 training log
└── results/
    ├── raf_db/                                    # Phase 2 training curves
    └── temporal/                                  # Confusion matrices, smoothing plot & evaluation JSON
```

---

## ⚡ Quickstart (Local Windows / Python 3.12)

### 1. Create Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install open-rppg "setuptools<81" mediapipe pandas scikit-learn seaborn
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```
*(Or omit `--index-url` if you have a CUDA GPU environment.)*

### 2. Run Live 3-Signal Webcam Stress Detection
```powershell
.\.venv\Scripts\python.exe inference\predict_realtime.py --webcam 0
```
* Sit in steady indoor lighting facing the camera; **`1/3 SIGNALS (BUFFERING HB/BVP)`** switches to **`3/3 SIGNALS (FACIAL+HB+BVP)`** after ~3–5 seconds once `open-rppg` locks onto your pulse.
* Press `q` or `ESC` to quit.

### 3. Evaluate Facial Temporal Stress Model (Offline Test Subjects 38–42)
```powershell
.\.venv\Scripts\python.exe evaluation\evaluate_temporal.py --data_dir data\ubfc_faces
```

---

## 📜 Technical Reference
For mathematical formulations, dataset protocols, fusion design details, and technical FAQs, see **[`explanation.md`](explanation.md)**.
