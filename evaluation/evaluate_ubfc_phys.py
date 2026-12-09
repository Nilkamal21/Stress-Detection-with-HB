"""
evaluation/evaluate_ubfc_phys.py
Evaluates the 3-Signal Stress Detection Pipeline (Facial + open-rppg HB + BVP/HRV)
on the UBFC-Phys dataset:
    - T1: Rest Baseline (0 = NOT STRESSED)
    - T2: Speech / Social Stress (1 = STRESSED)
    - T3: Arithmetic Stress (1 = STRESSED)

For each subject, T1 calibrates the subject's personal resting HR & RMSSD baseline,
and T2/T3 are evaluated against that resting baseline without touching model weights.
"""

import os
import re
import sys
import json
import faulthandler
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

faulthandler.enable()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from evaluation.evaluate_fusion import (
    _iter_video_frames,
    compute_binary_metrics,
    natural_sort_key,
    plot_confusion_matrix,
)
from inference.predict_realtime import RealtimeTemporalStressPipeline

UBFC_PHYS_RESULTS_DIR = os.path.join(config.RESULTS_DIR, "ubfc_phys")
TASK_LABELS = {"T1": 0, "T2": 1, "T3": 1}
VID_PATTERN = re.compile(r"vid_(s\d+)_(T[123])\.(avi|mp4|mov|mkv)$", re.IGNORECASE)


def discover_ubfc_phys_subjects(data_dir=None, tasks=("T1", "T2", "T3")):
    """Discovers UBFC-Phys subject folders containing vid_s*_T{1,2,3}.avi files."""
    search_roots = []
    if data_dir:
        search_roots.append(data_dir)
    search_roots.extend([
        "/kaggle/input/ubfc-phys",
        "/kaggle/input/datasets",
        "/kaggle/input",
        os.path.join(config.DATA_DIR, "ubfc_phys"),
        os.path.join(config.PROJECT_ROOT, "data"),
    ])

    wanted_tasks = {t.upper() for t in tasks}
    subjects = {}

    for root_dir in search_roots:
        if not root_dir or not os.path.exists(root_dir):
            continue
        for cur_root, _, files in os.walk(root_dir):
            for fname in files:
                m = VID_PATTERN.match(fname)
                if not m:
                    continue
                subj_id = m.group(1).lower()
                task = m.group(2).upper()
                if task not in wanted_tasks:
                    continue
                subjects.setdefault(subj_id, {})
                if task not in subjects[subj_id]:
                    subjects[subj_id][task] = os.path.join(cur_root, fname)

    ordered = []
    for subj_id in sorted(subjects.keys(), key=natural_sort_key):
        task_map = subjects[subj_id]
        if "T1" in task_map and any(t in task_map for t in ("T2", "T3")):
            ordered.append({"subject_id": subj_id, "tasks": task_map})
    return ordered


def evaluate_phys_task_video(
    pipeline,
    subj_id,
    task,
    video_path,
    keep_baseline,
    warmup_seconds=5.0,
    eval_interval=0.5,
    max_seconds=60.0,
    facial_threshold=0.60,
    video_backend="pyav",
):
    """Evaluates one UBFC-Phys task video (T1, T2, or T3)."""
    pipeline.reset(keep_baseline=keep_baseline)
    true_label = TASK_LABELS[task]
    true_state = "NOT STRESSED" if true_label == 0 else "STRESSED"

    rows = []
    next_eval_t = warmup_seconds
    next_log_t = 20.0

    for t_sec, duration_sec, frame_bgr in _iter_video_frames(video_path, backend=video_backend, max_seconds=max_seconds):
        _, telemetry = pipeline.process_frame(frame_bgr, frame_timestamp=t_sec, draw_hud=False)

        if t_sec >= next_log_t:
            next_log_t += 20.0
            hr_disp = f"{telemetry['heart_rate_bpm']:.1f}" if telemetry["heart_rate_bpm"] is not None else "buf"
            disp_dur = min(duration_sec, max_seconds) if (max_seconds and duration_sec > 0) else duration_sec
            print(
                f"      [{task}] t={t_sec:4.1f}s/{disp_dur:4.1f}s | {telemetry['verdict']} "
                f"({telemetry['combined_stress_prob']*100:.1f}%) | HR={hr_disp} | {telemetry['mode_label']}",
                flush=True,
            )

        if t_sec >= next_eval_t:
            next_eval_t += eval_interval
            facial_prob = float(telemetry["facial_stress_prob"])
            hrv_dict = telemetry.get("hrv") or {}
            rows.append({
                "subject_id": subj_id,
                "task": task,
                "time_sec": round(t_sec, 2),
                "true_label": true_label,
                "true_state": true_state,
                "pred_label": 1 if telemetry["is_stressed"] else 0,
                "verdict": telemetry["verdict"],
                "combined_stress_prob": round(float(telemetry["combined_stress_prob"]), 4),
                "facial_only_label": 1 if facial_prob >= facial_threshold else 0,
                "facial_only_prob": round(facial_prob, 4),
                "emotion": telemetry["emotion"],
                "emotion_conf": round(float(telemetry["emotion_conf"]), 4),
                "facial_score": round(float(telemetry["facial_score"]), 4),
                "heart_rate_bpm": round(float(telemetry["heart_rate_bpm"]), 2) if telemetry["heart_rate_bpm"] is not None else None,
                "sqi": round(float(telemetry["sqi"]), 4) if telemetry["sqi"] is not None else None,
                "rmssd": round(float(hrv_dict["rmssd"]), 2) if isinstance(hrv_dict, dict) and hrv_dict.get("rmssd") is not None else None,
                "mode_label": telemetry["mode_label"],
                "active_signals_count": int(telemetry["active_signals_count"]),
            })

    return rows


def write_ubfc_phys_markdown(summary, df, output_path):
    """Writes a clean result_ubfc_phys.md summary report."""
    fm = summary["fusion_metrics_all"]
    bm = summary["facial_only_baseline"]
    t13 = summary.get("fusion_metrics_T1_vs_T3")

    lines = [
        "# UBFC-Phys 3-Signal Stress Detection Evaluation Results",
        "",
        f"**Subjects Evaluated:** {len(summary['subjects_evaluated'])} (`{', '.join(summary['subjects_evaluated'])}`)",
        f"**Tasks:** `T1` = Rest (`NOT STRESSED`), `T2` = Speech Stress (`STRESSED`), `T3` = Arithmetic Stress (`STRESSED`) | `max_seconds = {summary['max_seconds']}`",
        "",
        "## 1. Overall Accuracy (3-Signal Fusion vs Facial-Only)",
        "",
        "| Model / Subset | Accuracy | Specificity (Rest) | Recall (Stress) | Precision | F1-Score | ROC-AUC | Windows |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **3-Signal Fusion (All Tasks)** | **{fm['accuracy_percent']:.2f}%** | "
            f"**{fm['specificity_percent']:.2f}%** | **{fm['recall_sensitivity_percent']:.2f}%** | "
            f"{fm['precision_percent']:.2f}% | **{fm['f1_percent']:.2f}%** | {fm['roc_auc_percent']:.2f}% | {fm['samples']} |"
        ),
    ]
    if t13:
        lines.append(
            f"| **3-Signal Fusion (T1 Rest vs T3 Math)** | **{t13['accuracy_percent']:.2f}%** | "
            f"**{t13['specificity_percent']:.2f}%** | **{t13['recall_sensitivity_percent']:.2f}%** | "
            f"{t13['precision_percent']:.2f}% | **{t13['f1_percent']:.2f}%** | {t13['roc_auc_percent']:.2f}% | {t13['samples']} |"
        )
    lines.extend([
        (
            f"| Facial-Only Baseline (`prob >= 0.60`) | {bm['accuracy_percent']:.2f}% | "
            f"{bm['specificity_percent']:.2f}% | {bm['recall_sensitivity_percent']:.2f}% | "
            f"{bm['precision_percent']:.2f}% | {bm['f1_percent']:.2f}% | {bm['roc_auc_percent']:.2f}% | {bm['samples']} |"
        ),
        "",
        "## 2. Per-Task Breakdown",
        "",
        "| Task | True State | Windows | 3-Signal Accuracy | Facial-Only Accuracy | Mean HR (BPM) | Mean RMSSD (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for task in ("T1", "T2", "T3"):
        sub = df[df["task"] == task]
        if len(sub) == 0:
            continue
        acc_3 = accuracy_score(sub["true_label"], sub["pred_label"]) * 100.0
        acc_f = accuracy_score(sub["true_label"], sub["facial_only_label"]) * 100.0
        hr_m = sub["heart_rate_bpm"].dropna().mean()
        rm_m = sub["rmssd"].dropna().mean()
        lines.append(
            f"| `{task}` | {sub['true_state'].iloc[0]} | {len(sub)} | {acc_3:.2f}% | {acc_f:.2f}% | "
            f"{hr_m:.1f} | {rm_m:.1f} |"
        )

    lines.extend([
        "",
        "## 3. Per-Subject Summary",
        "",
        "| Subject | Windows | 3-Signal Acc | Facial-Only Acc | T1 HR | T2/T3 HR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for s in summary["per_subject_summary"]:
        t1_hr = f"{s['t1_mean_hr']:.1f}" if s["t1_mean_hr"] is not None else "N/A"
        st_hr = f"{s['stress_mean_hr']:.1f}" if s["stress_mean_hr"] is not None else "N/A"
        lines.append(
            f"| `{s['subject_id']}` | {s['samples']} | {s['fusion_accuracy_percent']:.2f}% | "
            f"{s['facial_only_accuracy_percent']:.2f}% | {t1_hr} | {st_hr} |"
        )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_ubfc_phys_evaluation(
    data_dir=None,
    tasks=("T1", "T2", "T3"),
    max_subjects=None,
    max_seconds=60.0,
    warmup_seconds=5.0,
    eval_interval=0.5,
    facial_threshold=0.60,
    use_mediapipe=False,
    video_backend="pyav",
    write_result_md=True,
):
    print("=" * 72)
    print("  UBFC-Phys 3-Signal Stress Evaluation (Rest T1 vs Speech T2 & Math T3)")
    print("=" * 72)

    os.makedirs(UBFC_PHYS_RESULTS_DIR, exist_ok=True)
    discovered = discover_ubfc_phys_subjects(data_dir=data_dir, tasks=tasks)
    if not discovered:
        raise FileNotFoundError(
            "No UBFC-Phys subject videos (vid_s*_T{1,2,3}.avi) found. "
            "Attach UBFC_Phys in Kaggle or pass --data_dir."
        )

    if max_subjects is not None and max_subjects > 0:
        discovered = discovered[:max_subjects]

    print(f"[Dataset] Found {len(discovered)} UBFC-Phys subject(s): {[d['subject_id'] for d in discovered]}")

    pipeline = RealtimeTemporalStressPipeline(window_size=10, smooth_k=3, use_mediapipe=use_mediapipe)
    all_rows = []
    subject_summaries = []

    try:
        for idx, subj in enumerate(discovered, start=1):
            subj_id = subj["subject_id"]
            print(f"\n[{idx}/{len(discovered)}] Evaluating {subj_id}...")
            subj_rows = []

            for task in ("T1", "T2", "T3"):
                if task not in subj["tasks"]:
                    continue
                keep_base = (task != "T1")
                t_rows = evaluate_phys_task_video(
                    pipeline=pipeline,
                    subj_id=subj_id,
                    task=task,
                    video_path=subj["tasks"][task],
                    keep_baseline=keep_base,
                    warmup_seconds=warmup_seconds,
                    eval_interval=eval_interval,
                    max_seconds=max_seconds,
                    facial_threshold=facial_threshold,
                    video_backend=video_backend,
                )
                subj_rows.extend(t_rows)
                if task == "T1" and t_rows:
                    t1_settled = [
                        r for r in t_rows
                        if r["time_sec"] >= 15.0 and (r["sqi"] is None or r["sqi"] >= 0.20)
                    ]
                    if len(t1_settled) < 4:
                        t1_settled = t_rows
                    hr_vals = [r["heart_rate_bpm"] for r in t1_settled if r["heart_rate_bpm"] is not None]
                    rmssd_vals = [r["rmssd"] for r in t1_settled if r["rmssd"] is not None]
                    cal_hr = float(np.median(hr_vals)) if hr_vals else None
                    cal_rmssd = float(np.median(rmssd_vals)) if rmssd_vals else None
                    pipeline.fusion_engine.set_resting_baseline(
                        hr_baseline=cal_hr,
                        rmssd_baseline=cal_rmssd,
                        lock=True,
                    )

            if not subj_rows:
                continue

            all_rows.extend(subj_rows)
            df_s = pd.DataFrame(subj_rows)
            s_acc = accuracy_score(df_s["true_label"], df_s["pred_label"]) * 100.0
            f_acc = accuracy_score(df_s["true_label"], df_s["facial_only_label"]) * 100.0
            t1_hr = df_s[df_s["task"] == "T1"]["heart_rate_bpm"].dropna().mean()
            st_hr = df_s[df_s["task"] != "T1"]["heart_rate_bpm"].dropna().mean()

            print(
                f"  {subj_id} Summary -> Samples: {len(df_s)} | 3-Signal Acc: {s_acc:.2f}% | "
                f"Facial-Only Acc: {f_acc:.2f}% | T1 HR: {t1_hr:.1f} | T2/T3 HR: {st_hr:.1f}"
            )
            subject_summaries.append({
                "subject_id": subj_id,
                "samples": int(len(df_s)),
                "fusion_accuracy_percent": round(float(s_acc), 2),
                "facial_only_accuracy_percent": round(float(f_acc), 2),
                "t1_mean_hr": round(float(t1_hr), 2) if np.isfinite(t1_hr) else None,
                "stress_mean_hr": round(float(st_hr), 2) if np.isfinite(st_hr) else None,
            })
    finally:
        pipeline.close()

    df = pd.DataFrame(all_rows)
    pred_csv = os.path.join(UBFC_PHYS_RESULTS_DIR, "ubfc_phys_predictions.csv")
    df.to_csv(pred_csv, index=False)

    subj_csv = os.path.join(UBFC_PHYS_RESULTS_DIR, "ubfc_phys_subject_summary.csv")
    pd.DataFrame(subject_summaries).to_csv(subj_csv, index=False)

    targets = df["true_label"].to_numpy()
    fusion_metrics, cm_fusion = compute_binary_metrics(targets, df["pred_label"].to_numpy(), df["combined_stress_prob"].to_numpy())
    facial_metrics, _ = compute_binary_metrics(targets, df["facial_only_label"].to_numpy(), df["facial_only_prob"].to_numpy())

    t13_df = df[df["task"].isin(["T1", "T3"])]
    t13_metrics = None
    if len(t13_df) > 0 and t13_df["true_label"].nunique() > 1:
        t13_metrics, _ = compute_binary_metrics(
            t13_df["true_label"].to_numpy(),
            t13_df["pred_label"].to_numpy(),
            t13_df["combined_stress_prob"].to_numpy(),
        )

    cm_raw = os.path.join(UBFC_PHYS_RESULTS_DIR, "confusion_matrix_ubfc_phys.png")
    cm_norm = os.path.join(UBFC_PHYS_RESULTS_DIR, "confusion_matrix_ubfc_phys_normalized.png")
    plot_confusion_matrix(cm_fusion, cm_raw, "UBFC-Phys 3-Signal Confusion Matrix", normalize=False)
    plot_confusion_matrix(cm_fusion, cm_norm, "UBFC-Phys 3-Signal Confusion Matrix (Normalized)", normalize=True)

    summary = {
        "subjects_evaluated": [s["subject_id"] for s in discovered],
        "tasks": list(tasks),
        "max_seconds": max_seconds,
        "fusion_metrics_all": fusion_metrics,
        "fusion_metrics_T1_vs_T3": t13_metrics,
        "facial_only_baseline": facial_metrics,
        "per_subject_summary": subject_summaries,
        "artifacts": {
            "predictions_csv": pred_csv,
            "subject_summary_csv": subj_csv,
            "confusion_matrix_png": cm_raw,
            "confusion_matrix_normalized_png": cm_norm,
        },
    }

    summary_json = os.path.join(UBFC_PHYS_RESULTS_DIR, "ubfc_phys_evaluation_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if write_result_md:
        md_path = os.path.join(config.PROJECT_ROOT, "result_ubfc_phys.md")
        write_ubfc_phys_markdown(summary, df, md_path)
        print(f"  Saved Markdown Report : {md_path}")

    print("\n" + "=" * 72)
    print("  FINAL UBFC-PHYS EVALUATION SUMMARY")
    print("=" * 72)
    print(
        f"  [3-Signal Fusion (All) ] Acc: {fusion_metrics['accuracy_percent']:.2f}% | "
        f"Spec: {fusion_metrics['specificity_percent']:.2f}% | "
        f"Recall: {fusion_metrics['recall_sensitivity_percent']:.2f}% | "
        f"F1: {fusion_metrics['f1_percent']:.2f}% | AUC: {fusion_metrics['roc_auc_percent']:.2f}%"
    )
    if t13_metrics:
        print(
            f"  [3-Signal (T1 vs T3)   ] Acc: {t13_metrics['accuracy_percent']:.2f}% | "
            f"Spec: {t13_metrics['specificity_percent']:.2f}% | "
            f"Recall: {t13_metrics['recall_sensitivity_percent']:.2f}% | "
            f"F1: {t13_metrics['f1_percent']:.2f}% | AUC: {t13_metrics['roc_auc_percent']:.2f}%"
        )
    print(
        f"  [Facial-Only Baseline  ] Acc: {facial_metrics['accuracy_percent']:.2f}% | "
        f"Spec: {facial_metrics['specificity_percent']:.2f}% | "
        f"Recall: {facial_metrics['recall_sensitivity_percent']:.2f}% | "
        f"F1: {facial_metrics['f1_percent']:.2f}%"
    )
    print("=" * 72)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate 3-Signal Stress Fusion on UBFC-Phys")
    parser.add_argument("--data_dir", type=str, default=None, help="Root path containing UBFC-Phys s* folders")
    parser.add_argument("--tasks", nargs="+", default=["T1", "T2", "T3"], help="Tasks to evaluate (T1=Rest, T2=Speech, T3=Math)")
    parser.add_argument("--max_subjects", type=int, default=None, help="Limit number of subjects (optional)")
    parser.add_argument("--max_seconds", type=float, default=60.0, help="Max seconds per video (0 for full video)")
    parser.add_argument("--warmup_seconds", type=float, default=5.0, help="Initial warmup seconds skipped per video")
    parser.add_argument("--eval_interval", type=float, default=0.5, help="Evaluation interval in seconds")
    parser.add_argument("--facial_threshold", type=float, default=0.60, help="Facial-only comparison threshold")
    parser.add_argument("--use_mediapipe", action="store_true", help="Enable MediaPipe face detector")
    parser.add_argument("--video_backend", type=str, default="pyav", choices=["pyav", "cv2"], help="Video decoding backend")
    parser.add_argument("--no_result_md", action="store_true", help="Skip generating result_ubfc_phys.md")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ubfc_phys_evaluation(
        data_dir=args.data_dir,
        tasks=args.tasks,
        max_subjects=args.max_subjects,
        max_seconds=args.max_seconds,
        warmup_seconds=args.warmup_seconds,
        eval_interval=args.eval_interval,
        facial_threshold=args.facial_threshold,
        use_mediapipe=args.use_mediapipe,
        video_backend=args.video_backend,
        write_result_md=not args.no_result_md,
    )
