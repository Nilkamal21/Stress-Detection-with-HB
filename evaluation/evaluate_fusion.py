"""
evaluation/evaluate_fusion.py
Kaggle & Local Evaluation for the 3-Signal Multimodal Stress Detection Pipeline:
    1. Existing Facial Affect & Temporal Facial Stress (6 FPS BiGRU + Attention)
    2. Prebuilt Heart Beat (BPM via open-rppg FacePhys.rlap)
    3. Prebuilt BVP / HRV (RMSSD, SDNN, LF/HF via open-rppg + peak HRV)

Evaluates raw UBFC-rPPG videos (vid.avi at native ~30 FPS) across unseen test
subjects (subjects 38-42 by default), writes per-window predictions stating
whether each subject window is STRESSED or NOT STRESSED, and saves accuracy,
confusion matrices, and summary JSON under results/fusion/.
"""

import os
import re
import sys
import json
import faulthandler
import argparse
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns

faulthandler.enable()
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from datasets.temporal_dataset import SUBJECT_SPLITS
from inference.predict_realtime import RealtimeTemporalStressPipeline

FUSION_RESULTS_DIR = os.path.join(config.RESULTS_DIR, "fusion")
VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv")


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", str(s))]


def discover_ubfc_video_subjects(data_dir=None, allowed_subjects=None):
    """Locates UBFC subject folders containing raw video files (e.g. vid.avi)."""
    search_roots = []
    if data_dir:
        search_roots.append(data_dir)
    search_roots.extend([
        "/kaggle/input/ubfc-rppg-dataset",
        "/kaggle/input",
        config.UBFC_RAW_DIR,
        os.path.join(config.DATA_DIR, "ubfc_raw"),
        os.path.join(config.PROJECT_ROOT, "data"),
    ])

    allowed_lower = {s.lower().replace("_", "") for s in allowed_subjects} if allowed_subjects else None
    found = {}

    for root_dir in search_roots:
        if not root_dir or not os.path.exists(root_dir):
            continue
        for cur_root, _, files in os.walk(root_dir):
            folder_name = os.path.basename(cur_root.rstrip("\\/"))
            norm_name = folder_name.lower().replace("_", "")
            if allowed_lower is not None and norm_name not in allowed_lower:
                continue
            video_files = [f for f in files if f.lower().endswith(VIDEO_EXTENSIONS)]
            if not video_files:
                continue
            video_files.sort(key=lambda x: (0 if "vid" in x.lower() else 1, x.lower()))
            key = norm_name
            if key not in found:
                gt_path = None
                for gt_name in ("ground_truth.txt", "groundTruth.txt"):
                    cand = os.path.join(cur_root, gt_name)
                    if os.path.exists(cand):
                        gt_path = cand
                        break
                found[key] = {
                    "subject_id": folder_name,
                    "video_path": os.path.join(cur_root, video_files[0]),
                    "gt_path": gt_path,
                }

    return [found[k] for k in sorted(found.keys(), key=natural_sort_key)]


def parse_ubfc_gt_hr(gt_path):
    """Parses ground-truth Heart Rate (row 1) and timestamps (row 2) if present."""
    if not gt_path or not os.path.exists(gt_path):
        return None, None
    try:
        with open(gt_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) < 2:
            return None, None
        hr = np.array([float(x) for x in lines[1].split()], dtype=np.float32)
        ts = np.array([float(x) for x in lines[2].split()], dtype=np.float32) if len(lines) >= 3 else None
        return hr, ts
    except Exception:
        return None, None


def compute_binary_metrics(targets, preds, probs=None):
    """Computes accuracy, specificity, recall, precision, F1, ROC-AUC, and CM."""
    cm = confusion_matrix(targets, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = accuracy_score(targets, preds) * 100.0
    prec, rec, f1, _ = precision_recall_fscore_support(targets, preds, average="binary", zero_division=0)
    spec = (tn / max(tn + fp, 1)) * 100.0
    auc = 0.0
    if probs is not None and len(np.unique(targets)) > 1:
        try:
            auc = roc_auc_score(targets, probs) * 100.0
        except Exception:
            auc = 0.0
    return {
        "accuracy_percent": round(float(acc), 2),
        "specificity_percent": round(float(spec), 2),
        "recall_sensitivity_percent": round(float(rec * 100.0), 2),
        "precision_percent": round(float(prec * 100.0), 2),
        "f1_percent": round(float(f1 * 100.0), 2),
        "roc_auc_percent": round(float(auc), 2),
        "tn_calm_correct": int(tn),
        "fp_false_alarm": int(fp),
        "fn_missed_stress": int(fn),
        "tp_stress_correct": int(tp),
        "samples": int(len(targets)),
    }, cm


def plot_confusion_matrix(cm, output_path, title, normalize=False):
    class_names = ["NOT STRESSED (0)", "STRESSED (1)"]
    plt.figure(figsize=(6, 5))
    if normalize:
        cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".1%",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=True,
            annot_kws={"size": 13, "weight": "bold"},
        )
    else:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=True,
            annot_kws={"size": 13, "weight": "bold"},
        )
    plt.title(title, fontsize=11, pad=10, fontweight="bold")
    plt.xlabel("Predicted Verdict", fontsize=10)
    plt.ylabel("True Subject State", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _iter_video_frames(video_path, backend="pyav", max_seconds=None):
    """
    Yields (t_sec, duration_sec, frame_bgr) using PyAV (avoids Linux FFmpeg
    shared-library conflicts between OpenCV and open-rppg's PyAV) or OpenCV.
    """
    limit_sec = float(max_seconds) if (max_seconds is not None and float(max_seconds) > 0) else None
    if backend == "pyav":
        try:
            import av
            container = av.open(video_path)
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            fps = float(stream.average_rate) if stream.average_rate else 30.0
            if not np.isfinite(fps) or fps <= 1.0:
                fps = 30.0
            if stream.duration and stream.time_base:
                duration_sec = float(stream.duration * stream.time_base)
            elif stream.frames:
                duration_sec = float(stream.frames) / fps
            else:
                duration_sec = 0.0

            try:
                for idx, frame in enumerate(container.decode(stream)):
                    t_sec = float(frame.time) if frame.time is not None else (idx / fps)
                    if limit_sec is not None and t_sec > limit_sec:
                        break
                    img_bgr = frame.to_ndarray(format="bgr24")
                    rot = (-frame.rotation) % 360 if getattr(frame, "rotation", 0) else 0
                    if rot == 90:
                        img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
                    elif rot == 180:
                        img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_180)
                    elif rot == 270:
                        img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    yield t_sec, duration_sec, img_bgr
            finally:
                container.close()
            return
        except ImportError:
            pass

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / fps if total_frames > 0 else 0.0
    idx = 0
    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                break
            t_sec = idx / fps
            if limit_sec is not None and t_sec > limit_sec:
                break
            yield t_sec, duration_sec, frame_bgr
            idx += 1
    finally:
        cap.release()


def evaluate_subject_video(
    pipeline,
    subject_info,
    baseline_seconds=30.0,
    warmup_seconds=5.0,
    eval_interval=0.5,
    facial_threshold=0.60,
    video_backend="pyav",
):
    """Runs the 3-signal pipeline across one raw video and returns sample rows."""
    subj_id = subject_info["subject_id"]
    video_path = subject_info["video_path"]
    gt_hr_arr, gt_ts_arr = parse_ubfc_gt_hr(subject_info["gt_path"])

    pipeline.reset()
    rows = []
    next_eval_t = warmup_seconds
    next_log_t = 15.0

    for t_sec, duration_sec, frame_bgr in _iter_video_frames(video_path, backend=video_backend):
        _, telemetry = pipeline.process_frame(frame_bgr, frame_timestamp=t_sec, draw_hud=False)

        if t_sec >= next_log_t:
            next_log_t += 15.0
            hr_disp = f"{telemetry['heart_rate_bpm']:.1f}" if telemetry["heart_rate_bpm"] is not None else "buf"
            print(
                f"    t={t_sec:4.1f}s/{duration_sec:4.1f}s | {telemetry['verdict']} ({telemetry['combined_stress_prob']*100:.1f}%) | "
                f"HR={hr_disp} | {telemetry['mode_label']}",
                flush=True,
            )

        if t_sec >= next_eval_t:
            next_eval_t += eval_interval
            true_label = 0 if t_sec <= baseline_seconds else 1
            true_state = "NOT STRESSED" if true_label == 0 else "STRESSED"
            pred_label = 1 if telemetry["is_stressed"] else 0
            facial_prob = float(telemetry["facial_stress_prob"])
            facial_only_label = 1 if facial_prob >= facial_threshold else 0

            gt_hr_val = None
            if gt_hr_arr is not None and len(gt_hr_arr) > 0:
                if gt_ts_arr is not None and len(gt_ts_arr) == len(gt_hr_arr):
                    gt_hr_val = float(np.interp(t_sec, gt_ts_arr - gt_ts_arr[0], gt_hr_arr))
                elif duration_sec > 0:
                    t_grid = np.linspace(0.0, duration_sec, len(gt_hr_arr))
                    gt_hr_val = float(np.interp(t_sec, t_grid, gt_hr_arr))

            hrv_dict = telemetry.get("hrv") or {}
            rows.append({
                "subject_id": subj_id,
                "time_sec": round(t_sec, 2),
                "true_label": true_label,
                "true_state": true_state,
                "pred_label": pred_label,
                "verdict": telemetry["verdict"],
                "combined_stress_prob": round(float(telemetry["combined_stress_prob"]), 4),
                "facial_only_label": facial_only_label,
                "facial_only_prob": round(facial_prob, 4),
                "emotion": telemetry["emotion"],
                "emotion_conf": round(float(telemetry["emotion_conf"]), 4),
                "facial_score": round(float(telemetry["facial_score"]), 4),
                "heart_rate_bpm": round(float(telemetry["heart_rate_bpm"]), 2) if telemetry["heart_rate_bpm"] is not None else None,
                "gt_hr_bpm": round(gt_hr_val, 2) if gt_hr_val is not None else None,
                "sqi": round(float(telemetry["sqi"]), 4) if telemetry["sqi"] is not None else None,
                "rmssd": round(float(hrv_dict["rmssd"]), 2) if isinstance(hrv_dict, dict) and hrv_dict.get("rmssd") is not None else None,
                "mode_label": telemetry["mode_label"],
                "active_signals_count": int(telemetry["active_signals_count"]),
            })

    return rows


def write_result_markdown(summary, df, output_path):
    """Writes a clean result.md report from verified UBFC evaluation outputs."""
    fm = summary["fusion_metrics_all_windows"]
    bm = summary["facial_only_baseline_same_windows"]
    a3 = summary.get("fusion_metrics_3_of_3_active")
    hr = summary.get("open_rppg_hr_metrics")

    lines = [
        "# UBFC-rPPG 3-Signal Stress Detection Evaluation Results",
        "",
        f"**Split Evaluated:** `{summary['split']}` (`{', '.join(summary['subjects_evaluated'])}`)",
        f"**Protocol:** Calm Baseline (`<= {summary['baseline_seconds']:.0f}s` = `NOT STRESSED`) vs. Mental Arithmetic Stress (`> {summary['baseline_seconds']:.0f}s` = `STRESSED`), `warmup = {summary['warmup_seconds']:.1f}s`, `eval_interval = {summary['eval_interval_seconds']:.1f}s`",
        "",
        "## 1. Overall Accuracy & Stress Classification Comparison",
        "",
        "| Model | Accuracy | Specificity (Calm) | Recall (Stress) | Precision | F1-Score | ROC-AUC | Windows |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **3-Signal Fusion (Facial + HB + BVP/HRV)** | **{fm['accuracy_percent']:.2f}%** | "
            f"**{fm['specificity_percent']:.2f}%** | **{fm['recall_sensitivity_percent']:.2f}%** | "
            f"{fm['precision_percent']:.2f}% | **{fm['f1_percent']:.2f}%** | {fm['roc_auc_percent']:.2f}% | {fm['samples']} |"
        ),
    ]
    if a3:
        lines.append(
            f"| **3-Signal Fusion (3/3 Active Only)** | {a3['accuracy_percent']:.2f}% | "
            f"{a3['specificity_percent']:.2f}% | {a3['recall_sensitivity_percent']:.2f}% | "
            f"{a3['precision_percent']:.2f}% | {a3['f1_percent']:.2f}% | {a3['roc_auc_percent']:.2f}% | {a3['samples']} |"
        )
    lines.extend([
        (
            f"| Facial-Only Baseline (`facial_prob >= 0.60`) | {bm['accuracy_percent']:.2f}% | "
            f"{bm['specificity_percent']:.2f}% | {bm['recall_sensitivity_percent']:.2f}% | "
            f"{bm['precision_percent']:.2f}% | {bm['f1_percent']:.2f}% | {bm['roc_auc_percent']:.2f}% | {bm['samples']} |"
        ),
        "",
        "### Confusion Matrix (3-Signal Fusion)",
        f"- **True Calm (`NOT STRESSED` correct):** {fm['tn_calm_correct']}",
        f"- **False Alarms (Calm predicted `STRESSED`):** {fm['fp_false_alarm']}",
        f"- **True Stress (`STRESSED` correct):** {fm['tp_stress_correct']}",
        f"- **Missed Stress (Stress predicted `NOT STRESSED`):** {fm['fn_missed_stress']}",
        "",
    ])

    if hr:
        lines.extend([
            "## 2. `open-rppg` Heart Rate Telemetry Accuracy (vs. `ground_truth.txt`)",
            f"- **Heart Rate MAE:** `{hr['mae_bpm']:.2f} BPM`",
            f"- **Heart Rate RMSE:** `{hr['rmse_bpm']:.2f} BPM`",
            f"- **Pearson Correlation ($r$):** `{hr['pearson_r']:.4f}` ({hr['samples']} samples)",
            "",
        ])

    lines.extend([
        "## 3. Per-Subject Breakdown",
        "",
        "| Subject | Windows | 3-Signal Acc | Facial-Only Acc | 3/3 Active % | Mean Pred HR | Mean GT HR | HR MAE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for s in summary["per_subject_summary"]:
        p_hr = f"{s['mean_pred_hr_bpm']:.1f}" if s["mean_pred_hr_bpm"] is not None else "N/A"
        g_hr = f"{s['mean_gt_hr_bpm']:.1f}" if s["mean_gt_hr_bpm"] is not None else "N/A"
        mae = f"{s['hr_mae_bpm']:.2f}" if s["hr_mae_bpm"] is not None else "N/A"
        lines.append(
            f"| `{s['subject_id']}` | {s['samples']} | {s['fusion_accuracy_percent']:.2f}% | "
            f"{s['facial_only_accuracy_percent']:.2f}% | {s['three_signal_active_percent']:.1f}% | "
            f"{p_hr} | {g_hr} | {mae} |"
        )

    calm_samples = df[df["true_label"] == 0].head(3)
    stress_samples = df[df["true_label"] == 1].head(3)
    sample_df = pd.concat([calm_samples, stress_samples], ignore_index=True)
    if len(sample_df) > 0:
        lines.extend([
            "",
            "## 4. Sample Predictions (3-Signal Telemetry & Verdict)",
            "",
            "| Subject | Time (s) | True State | Predicted Verdict | Combined % | Emotion | Facial Score | HR (BPM) | RMSSD (ms) | Mode |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for _, r in sample_df.iterrows():
            hr_s = f"{r['heart_rate_bpm']:.1f}" if pd.notna(r["heart_rate_bpm"]) else "N/A"
            rm_s = f"{r['rmssd']:.1f}" if pd.notna(r["rmssd"]) else "N/A"
            lines.append(
                f"| `{r['subject_id']}` | {r['time_sec']:.1f} | {r['true_state']} | **{r['verdict']}** | "
                f"{r['combined_stress_prob']*100:.1f}% | {r['emotion']} | {r['facial_score']*100:.1f}% | "
                f"{hr_s} | {rm_s} | {r['mode_label']} |"
            )

    lines.extend([
        "",
        "## 5. Generated Artifacts",
        "- `results/fusion/fusion_predictions.csv` — Per-timestamp 3-signal inputs and `STRESSED` / `NOT STRESSED` verdicts",
        "- `results/fusion/fusion_subject_summary.csv` — Per-subject accuracy and HR metrics",
        "- `results/fusion/fusion_evaluation_summary.json` — Full metrics JSON",
        "- `results/fusion/confusion_matrix_fusion.png` & `confusion_matrix_fusion_normalized.png`",
        "",
    ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_fusion_evaluation(
    data_dir=None,
    split="test",
    subjects=None,
    baseline_seconds=30.0,
    warmup_seconds=5.0,
    eval_interval=0.5,
    facial_threshold=0.60,
    write_result_md=True,
    use_mediapipe=False,
    video_backend="pyav",
):
    print("=" * 72)
    print("  3-Signal Stress Fusion Evaluation (Facial + open-rppg HB + BVP/HRV)")
    print("=" * 72)

    os.makedirs(FUSION_RESULTS_DIR, exist_ok=True)

    if subjects:
        allowed = list(subjects)
    elif split in SUBJECT_SPLITS:
        allowed = SUBJECT_SPLITS[split]
    elif split == "all":
        allowed = None
    else:
        raise ValueError(f"Invalid split '{split}'. Use 'test', 'val', 'train', 'all', or --subjects.")

    discovered = discover_ubfc_video_subjects(data_dir=data_dir, allowed_subjects=allowed)
    if not discovered:
        raise FileNotFoundError(
            f"No UBFC raw subject videos found (split={split}, data_dir={data_dir}). "
            "Pass --data_dir pointing to the raw UBFC dataset folder containing subject*/vid.avi."
        )

    print(f"[Dataset] Found {len(discovered)} subject video(s): {[d['subject_id'] for d in discovered]}")

    pipeline = RealtimeTemporalStressPipeline(window_size=10, smooth_k=3, use_mediapipe=use_mediapipe)
    all_rows = []
    subject_summaries = []

    try:
        for idx, subj in enumerate(discovered, start=1):
            print(f"\n[{idx}/{len(discovered)}] Evaluating {subj['subject_id']} ({subj['video_path']})...")
            rows = evaluate_subject_video(
                pipeline=pipeline,
                subject_info=subj,
                baseline_seconds=baseline_seconds,
                warmup_seconds=warmup_seconds,
                eval_interval=eval_interval,
                facial_threshold=facial_threshold,
                video_backend=video_backend,
            )
            if not rows:
                print(f"  [WARN] No evaluation samples produced for {subj['subject_id']}.")
                continue

            all_rows.extend(rows)
            df_s = pd.DataFrame(rows)
            s_acc = accuracy_score(df_s["true_label"], df_s["pred_label"]) * 100.0
            f_acc = accuracy_score(df_s["true_label"], df_s["facial_only_label"]) * 100.0
            stressed_pct = (df_s["pred_label"].mean()) * 100.0
            active3_pct = (df_s["active_signals_count"] == 3).mean() * 100.0

            hr_valid = df_s.dropna(subset=["heart_rate_bpm", "gt_hr_bpm"])
            hr_mae = float(np.mean(np.abs(hr_valid["heart_rate_bpm"] - hr_valid["gt_hr_bpm"]))) if len(hr_valid) > 0 else None

            print(
                f"  Samples: {len(df_s)} | 3-Signal Acc: {s_acc:.2f}% | Facial-Only Acc: {f_acc:.2f}% | "
                f"3/3 Active: {active3_pct:.1f}% | Pred Stressed: {stressed_pct:.1f}%"
                + (f" | HR MAE: {hr_mae:.2f} BPM" if hr_mae is not None else "")
            )

            subject_summaries.append({
                "subject_id": subj["subject_id"],
                "samples": int(len(df_s)),
                "fusion_accuracy_percent": round(float(s_acc), 2),
                "facial_only_accuracy_percent": round(float(f_acc), 2),
                "three_signal_active_percent": round(float(active3_pct), 2),
                "mean_pred_hr_bpm": round(float(df_s["heart_rate_bpm"].dropna().mean()), 2) if df_s["heart_rate_bpm"].notna().any() else None,
                "mean_gt_hr_bpm": round(float(df_s["gt_hr_bpm"].dropna().mean()), 2) if df_s["gt_hr_bpm"].notna().any() else None,
                "hr_mae_bpm": round(hr_mae, 2) if hr_mae is not None else None,
            })
    finally:
        pipeline.close()

    if not all_rows:
        raise RuntimeError("Evaluation produced zero samples across all discovered videos.")

    df = pd.DataFrame(all_rows)
    pred_csv_path = os.path.join(FUSION_RESULTS_DIR, "fusion_predictions.csv")
    df.to_csv(pred_csv_path, index=False)

    subj_csv_path = os.path.join(FUSION_RESULTS_DIR, "fusion_subject_summary.csv")
    pd.DataFrame(subject_summaries).to_csv(subj_csv_path, index=False)

    targets = df["true_label"].to_numpy()
    fusion_preds = df["pred_label"].to_numpy()
    fusion_probs = df["combined_stress_prob"].to_numpy()
    facial_preds = df["facial_only_label"].to_numpy()
    facial_probs = df["facial_only_prob"].to_numpy()

    fusion_metrics, cm_fusion = compute_binary_metrics(targets, fusion_preds, fusion_probs)
    facial_metrics, _ = compute_binary_metrics(targets, facial_preds, facial_probs)

    active3_df = df[df["active_signals_count"] == 3]
    active3_metrics = None
    if len(active3_df) > 0:
        active3_metrics, _ = compute_binary_metrics(
            active3_df["true_label"].to_numpy(),
            active3_df["pred_label"].to_numpy(),
            active3_df["combined_stress_prob"].to_numpy(),
        )

    hr_eval = df.dropna(subset=["heart_rate_bpm", "gt_hr_bpm"])
    hr_metrics = None
    if len(hr_eval) > 0:
        err = hr_eval["heart_rate_bpm"].to_numpy() - hr_eval["gt_hr_bpm"].to_numpy()
        corr = 0.0
        if len(hr_eval) > 2 and np.std(hr_eval["gt_hr_bpm"]) > 1e-6 and np.std(hr_eval["heart_rate_bpm"]) > 1e-6:
            corr = float(np.corrcoef(hr_eval["gt_hr_bpm"], hr_eval["heart_rate_bpm"])[0, 1])
        hr_metrics = {
            "samples": int(len(hr_eval)),
            "mae_bpm": round(float(np.mean(np.abs(err))), 2),
            "rmse_bpm": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "pearson_r": round(corr, 4),
        }

    cm_raw_path = os.path.join(FUSION_RESULTS_DIR, "confusion_matrix_fusion.png")
    cm_norm_path = os.path.join(FUSION_RESULTS_DIR, "confusion_matrix_fusion_normalized.png")
    plot_confusion_matrix(cm_fusion, cm_raw_path, "3-Signal Fusion Confusion Matrix", normalize=False)
    plot_confusion_matrix(cm_fusion, cm_norm_path, "3-Signal Fusion Confusion Matrix (Normalized)", normalize=True)

    summary = {
        "split": split,
        "subjects_evaluated": [s["subject_id"] for s in discovered],
        "baseline_seconds": baseline_seconds,
        "warmup_seconds": warmup_seconds,
        "eval_interval_seconds": eval_interval,
        "fusion_decision_threshold": pipeline.fusion_engine.decision_threshold,
        "fusion_metrics_all_windows": fusion_metrics,
        "fusion_metrics_3_of_3_active": active3_metrics,
        "facial_only_baseline_same_windows": facial_metrics,
        "open_rppg_hr_metrics": hr_metrics,
        "per_subject_summary": subject_summaries,
        "artifacts": {
            "predictions_csv": pred_csv_path,
            "subject_summary_csv": subj_csv_path,
            "confusion_matrix_png": cm_raw_path,
            "confusion_matrix_normalized_png": cm_norm_path,
        },
    }

    summary_path = os.path.join(FUSION_RESULTS_DIR, "fusion_evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if write_result_md:
        result_md_path = os.path.join(config.PROJECT_ROOT, "result.md")
        write_result_markdown(summary, df, result_md_path)
        print(f"  Saved Markdown Report : {result_md_path}")

    print("\n" + "=" * 72)
    print("  FINAL UBFC EVALUATION SUMMARY")
    print("=" * 72)
    print(
        f"  [3-Signal Fusion (All)] Acc: {fusion_metrics['accuracy_percent']:.2f}% | "
        f"Spec: {fusion_metrics['specificity_percent']:.2f}% | "
        f"Recall: {fusion_metrics['recall_sensitivity_percent']:.2f}% | "
        f"Prec: {fusion_metrics['precision_percent']:.2f}% | "
        f"F1: {fusion_metrics['f1_percent']:.2f}% | "
        f"AUC: {fusion_metrics['roc_auc_percent']:.2f}%"
    )
    if active3_metrics:
        print(
            f"  [3-Signal (3/3 Active)] Acc: {active3_metrics['accuracy_percent']:.2f}% | "
            f"Spec: {active3_metrics['specificity_percent']:.2f}% | "
            f"Recall: {active3_metrics['recall_sensitivity_percent']:.2f}% | "
            f"F1: {active3_metrics['f1_percent']:.2f}% ({active3_metrics['samples']} windows)"
        )
    print(
        f"  [Facial-Only Baseline ] Acc: {facial_metrics['accuracy_percent']:.2f}% | "
        f"Spec: {facial_metrics['specificity_percent']:.2f}% | "
        f"Recall: {facial_metrics['recall_sensitivity_percent']:.2f}% | "
        f"F1: {facial_metrics['f1_percent']:.2f}%"
    )
    if hr_metrics:
        print(
            f"  [open-rppg Heart Rate ] MAE: {hr_metrics['mae_bpm']:.2f} BPM | "
            f"RMSE: {hr_metrics['rmse_bpm']:.2f} BPM | r: {hr_metrics['pearson_r']:.4f}"
        )
    print(f"\n  Saved Predictions CSV : {pred_csv_path}")
    print(f"  Saved Summary JSON    : {summary_path}")
    print("=" * 72)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate 3-Signal Stress Fusion on raw UBFC-rPPG videos")
    parser.add_argument("--data_dir", type=str, default=None, help="Root path containing UBFC subject folders with vid.avi")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val", "train", "all"], help="Subject split to evaluate")
    parser.add_argument("--subjects", nargs="+", default=None, help="Optional explicit subject IDs (e.g. subject38 subject39)")
    parser.add_argument("--baseline_seconds", type=float, default=30.0, help="Calm baseline duration in seconds")
    parser.add_argument("--warmup_seconds", type=float, default=5.0, help="Initial seconds skipped while open-rppg warms up")
    parser.add_argument("--eval_interval", type=float, default=0.5, help="Evaluation sampling interval in seconds")
    parser.add_argument("--facial_threshold", type=float, default=0.60, help="Facial-only baseline comparison threshold")
    parser.add_argument("--no_result_md", action="store_true", help="Skip generating result.md at repo root")
    parser.add_argument("--use_mediapipe", action="store_true", help="Enable MediaPipe face detector (default uses open-rppg BlazeFace/center crop)")
    parser.add_argument("--video_backend", type=str, default="pyav", choices=["pyav", "cv2"], help="Video decoding backend")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_fusion_evaluation(
        data_dir=args.data_dir,
        split=args.split,
        subjects=args.subjects,
        baseline_seconds=args.baseline_seconds,
        warmup_seconds=args.warmup_seconds,
        eval_interval=args.eval_interval,
        facial_threshold=args.facial_threshold,
        write_result_md=not args.no_result_md,
        use_mediapipe=args.use_mediapipe,
        video_backend=args.video_backend,
    )
