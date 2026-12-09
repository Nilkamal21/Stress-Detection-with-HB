"""
inference/predict_realtime.py
Phase 4 (Real-Time Temporal Stress Inference HUD) — Steps 23, 24, 25 & 26.

Implements real-time sliding window temporal inference over live webcam or recorded video:
1. Continuous frame capture and real-time face detection/tracking (MediaPipe BlazeFace).
2. Standardized 224x224 face normalization and feature extraction (Phase 2 Backbone).
3. Rolling 10-frame sliding window buffer [F_t-9, ..., F_t].
4. Facial Stress Inference (untouched Phase 3 BiGRU + Step 22 Temporal Smoothing).
5. Prebuilt Zero-Training Physiological Inference via open-rppg:
   - Real-Time Heart Rate Telemetry (Continuous BPM + SQI + HRV)
   - Real-Time Blood Volume Pulse (BVP) Oscilloscope Waveform Display
6. Overlays a medical-grade Heads-Up Display (HUD) with live gauges and telemetry.
"""

import os
import sys
import time
import json
import logging
import warnings
import argparse
from collections import deque
import numpy as np
import cv2
import torch
from torchvision import transforms
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks
import rppg

logging.getLogger("open-rppg").setLevel(logging.ERROR)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.efficientnet_encoder import EfficientNetEncoder
from models.emotion_classifier import EmotionClassifier, EndToEndEmotionModel
from models.temporal_model import TemporalStressGRU, TwoStreamTemporalStressGRU
from datasets.rafdb_dataset import RAFDB_IDX_TO_NAME
from inference.stress_fusion import StressFusionEngine

REALTIME_RESULTS_DIR = os.path.join(config.RESULTS_DIR, "realtime")


class RealtimeTemporalStressPipeline:
    """
    End-to-End Real-Time Facial Stress & open-rppg Physiological Inference Engine.
    Maintains a rolling temporal buffer of 10 frames for facial stress (untouched)
    and uses open-rppg for Heart Rate (BPM), HRV, and BVP waveform extraction.
    """
    def __init__(self, window_size=10, smooth_k=3, device=None, rppg_model_name="FacePhys.rlap", use_mediapipe=True):
        self.window_size = window_size
        self.smooth_k = smooth_k
        self.use_mediapipe = use_mediapipe
        self._has_processed_frames = False
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Feature Extractor (Phase 2 Model)
        self.encoder = EfficientNetEncoder(pretrained=False)
        self.classifier = EmotionClassifier(
            feature_dim=self.encoder.feature_dim,
            num_classes=7,
            hidden_dim=config.CLASSIFIER_HIDDEN_DIM,
            dropout_rate=config.CLASSIFIER_DROPOUT,
        )
        self.phase2_model = EndToEndEmotionModel(
            encoder=self.encoder,
            classifier=self.classifier,
            num_classes=7
        )

        phase2_ckpt = os.path.join(config.CHECKPOINTS_DIR, "best_rafdb_affective_model.pth")
        if not os.path.exists(phase2_ckpt):
            import glob
            parts = sorted(glob.glob(f"{phase2_ckpt}.part*"))
            if parts:
                print(f"[Auto-Reassembly] Reassembling {len(parts)} chunks into {phase2_ckpt}...")
                with open(phase2_ckpt, "wb") as out_f:
                    for pt in parts:
                        with open(pt, "rb") as in_f:
                            out_f.write(in_f.read())
                print(f"[Auto-Reassembly] Done! {phase2_ckpt} is ready.")
        if os.path.exists(phase2_ckpt):
            print(f"[Phase 2 Model] Loading: {phase2_ckpt}")
            ckpt = torch.load(phase2_ckpt, map_location=self.device, weights_only=False)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            self.phase2_model.load_state_dict(state_dict)
        else:
            print("[WARN] Phase 2 model checkpoint not found! Using initialized weights.")

        self.phase2_model = self.phase2_model.to(self.device).eval()

        # 2. Recurrent Temporal Model (Phase 3 Multi-Task GRU)
        candidate_p3 = [
            os.path.join(config.CHECKPOINTS_DIR, "best_temporal_stress_model_twostream.pth"),
            os.path.join(config.CHECKPOINTS_DIR, "best_temporal_stress_model.pth"),
        ]
        phase3_ckpt = None
        for cp in candidate_p3:
            if os.path.exists(cp):
                phase3_ckpt = cp
                break

        hidden_dim = 64
        t_state_dict = None
        self.is_two_stream = False
        self.micro_window_size = self.window_size
        self.macro_window_size = 30
        self.macro_span_frames = 60

        if phase3_ckpt is not None:
            print(f"[Phase 3 Model] Loading: {phase3_ckpt}")
            ckpt = torch.load(phase3_ckpt, map_location=self.device, weights_only=False)
            t_state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            self.is_two_stream = bool(ckpt.get("two_stream", False) or "gru_micro.weight_ih_l0" in t_state_dict)

            if self.is_two_stream:
                self.micro_window_size = ckpt.get("micro_window_size", self.window_size)
                self.macro_window_size = ckpt.get("macro_window_size", 30)
                self.macro_span_frames = ckpt.get("macro_span_frames", 60)
                if "gru_micro.weight_ih_l0" in t_state_dict:
                    hidden_dim = t_state_dict["gru_micro.weight_ih_l0"].shape[0] // 3
                else:
                    hidden_dim = ckpt.get("hidden_dim", 64)
                print(f"[OK] Loaded Multi-Scale Two-Stream GRU (Micro: {self.micro_window_size}f, Macro: {self.macro_window_size}f/{self.macro_span_frames}f, hidden_dim={hidden_dim})")
            else:
                if "gru.weight_ih_l0" in t_state_dict:
                    hidden_dim = t_state_dict["gru.weight_ih_l0"].shape[0] // 3
                else:
                    hidden_dim = ckpt.get("hidden_dim", 64)
                print(f"[OK] Loaded Single-Stream GRU (Window: {self.window_size}f, hidden_dim={hidden_dim})")
        else:
            print("[WARN] Phase 3 temporal checkpoint not found! Using initialized weights.")

        if self.is_two_stream:
            self.temporal_gru = TwoStreamTemporalStressGRU(
                input_dim=self.encoder.feature_dim,
                hidden_dim=hidden_dim,
                num_layers=2,
                num_classes=2,
                micro_window_size=self.micro_window_size,
                macro_window_size=self.macro_window_size,
                bidirectional=True
            )
        else:
            self.temporal_gru = TemporalStressGRU(
                input_dim=self.encoder.feature_dim,
                hidden_dim=hidden_dim,
                num_layers=2,
                num_classes=2,
                window_size=self.window_size,
                bidirectional=True
            )

        if t_state_dict is not None:
            self.temporal_gru.load_state_dict(t_state_dict, strict=False)

        self.temporal_gru = self.temporal_gru.to(self.device).eval()

        # 3. Rolling Temporal Buffers & Telemetry History
        self.feature_buffer = deque(maxlen=self.micro_window_size)
        self.macro_feature_buffer = deque(maxlen=self.macro_span_frames)
        self.smooth_buffer = deque(maxlen=self.smooth_k)
        self.hr_smooth_buffer = deque(maxlen=6)
        self._hr_reject_streak = 0
        self.bvp_history = deque(maxlen=80)
        self._last_facial_sample_ts = 0.0
        self._facial_sample_interval = 1.0 / 6.0

        # 3b. Prebuilt open-rppg Physiological Extractor (HR + BVP + HRV, zero training)
        self.rppg_model_name = rppg_model_name
        self.rppg_model = rppg.Model(rppg_model_name)
        self.rppg_model.__enter__()
        self._rppg_active = True
        self._last_rppg_query_ts = None
        self.latest_hr_bpm = None
        self.latest_sqi = None
        self.latest_hrv = {}
        self.fusion_engine = StressFusionEngine(smooth_k=self.smooth_k)
        print(f"[open-rppg] Initialized '{rppg_model_name}' for HB & BVP extraction.")

        # 4. Image Preprocessing Transform
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
        ])

        # 5. Face Detector (MediaPipe BlazeFace with open-rppg box / center-face fallback)
        self.detector = None
        if self.use_mediapipe:
            try:
                from preprocessing.mediapipe_face_detector import MediaPipeFaceDetector
                self.detector = MediaPipeFaceDetector()
                print("[Face Detector] MediaPipe BlazeFace initialized successfully.")
            except Exception as e:
                print(f"[Face Detector] MediaPipe unavailable ({e}), using fallback tracker.")
        else:
            print("[Face Detector] MediaPipe disabled; using open-rppg/center-face tracker.")

        print(f"[Pipeline] Initialized on {self.device} (Buffer={window_size}, SmoothK={smooth_k})")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        """Cleanly shuts down open-rppg background threads."""
        if getattr(self, "_rppg_active", False) and getattr(self, "rppg_model", None) is not None:
            try:
                self.rppg_model.__exit__(None, None, None)
            finally:
                self._rppg_active = False

    def reset(self, keep_baseline=False):
        """Resets all rolling buffers and open-rppg state between subjects/videos."""
        self.feature_buffer.clear()
        self.macro_feature_buffer.clear()
        self.smooth_buffer.clear()
        self.hr_smooth_buffer.clear()
        self._hr_reject_streak = 0
        self.bvp_history.clear()
        self._last_facial_sample_ts = 0.0
        self._last_rppg_query_ts = None
        self.latest_hr_bpm = None
        self.latest_sqi = None
        self.latest_hrv = {}
        self.fusion_engine.reset(keep_baseline=keep_baseline)
        if self._has_processed_frames:
            self.close()
            self.rppg_model = rppg.Model(self.rppg_model_name)
            self.rppg_model.__enter__()
            self._rppg_active = True
            self._has_processed_frames = False

    def detect_face(self, frame_bgr):
        """Detects the primary face bounding box (x, y, w, h) via MediaPipe or crop heuristic."""
        h, w = frame_bgr.shape[:2]

        if 0.75 <= (w / h) <= 1.25 and w <= 320:
            return (0, 0, w, h), True

        if self.detector is not None:
            try:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                best = self.detector.detect_primary_face(rgb)
                if best is not None:
                    bx, by, bw, bh = best["box"]
                    return (max(0, bx), max(0, by), bw, bh), True
            except Exception:
                pass

        # Fallback 1: reuse open-rppg's ONNX BlazeFace tracked box if available
        if getattr(self, "_rppg_active", False) and getattr(self.rppg_model, "box", None) is not None:
            try:
                box = self.rppg_model.box  # shape ((y1, y2), (x1, x2))
                y1_b, y2_b = int(box[0][0]), int(box[0][1])
                x1_b, x2_b = int(box[1][0]), int(box[1][1])
                if (x2_b - x1_b) > 20 and (y2_b - y1_b) > 20:
                    return (max(0, x1_b), max(0, y1_b), x2_b - x1_b, y2_b - y1_b), True
            except Exception:
                pass

        crop_dim = int(min(h, w) * 0.85)
        x1 = (w - crop_dim) // 2
        y1 = (h - crop_dim) // 2
        return (x1, y1, crop_dim, crop_dim), False

    def preprocess_face(self, face_bgr):
        """Resizes cropped face to 224x224 and normalizes for network input."""
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (config.INPUT_SIZE, config.INPUT_SIZE))
        tensor = self.transform(face_resized).unsqueeze(0).to(self.device)
        return tensor

    def _update_hr_robust(self, hr_val, sqi_val):
        """Rejects 2x/0.5x harmonic spikes & motion drops and updates HR with a rolling median."""
        if hr_val is None or not np.isfinite(hr_val):
            return
        hr = float(hr_val)
        if hr < 48.0 or hr > 165.0:
            return
        sqi = float(sqi_val) if (sqi_val is not None and np.isfinite(sqi_val)) else 0.5

        base_hr = getattr(self.fusion_engine, "hr_baseline", None)
        if base_hr is not None and getattr(self.fusion_engine, "baseline_locked", False):
            # Reject speech/motion sub-harmonic dips well below resting HR unless signal quality is very high.
            if hr < max(50.0, 0.72 * float(base_hr)) and sqi < 0.70:
                return

        if len(self.hr_smooth_buffer) >= 3:
            med = float(np.median(self.hr_smooth_buffer))
            is_harmonic_jump = abs(hr - 2.0 * med) < 18.0 and med >= 58.0 and hr > 130.0
            is_noisy_jump = abs(hr - med) > 20.0 and sqi < 0.55
            if is_harmonic_jump or is_noisy_jump:
                self._hr_reject_streak += 1
                if self._hr_reject_streak < 6 or sqi < 0.35:
                    return
                self.hr_smooth_buffer.clear()
        self._hr_reject_streak = 0
        self.hr_smooth_buffer.append(hr)
        self.latest_hr_bpm = float(np.median(self.hr_smooth_buffer))

    def _estimate_hrv_from_bvp(self, bvp_wave, fs=30.0):
        """Computes fallback RMSSD and SDNN directly from upsampled BVP peaks."""
        arr = np.asarray(bvp_wave, dtype=np.float64)
        if len(arr) < int(fs * 4):
            return {}
        try:
            t_orig = np.arange(len(arr), dtype=np.float64) / fs
            up_fs = 120.0
            t_up = np.linspace(t_orig[0], t_orig[-1], int(round((t_orig[-1] - t_orig[0]) * up_fs)))
            bvp_up = CubicSpline(t_orig, arr)(t_up)
            peaks, _ = find_peaks(bvp_up, distance=int(0.46 * up_fs), prominence=0.45)
            if len(peaks) < 5:
                return {}
            ibis_ms = np.diff(peaks) / up_fs * 1000.0
            ibis_ms = ibis_ms[(ibis_ms >= 420.0) & (ibis_ms <= 1400.0)]
            if len(ibis_ms) < 4:
                return {}
            rmssd = float(np.sqrt(np.mean(np.diff(ibis_ms) ** 2)))
            sdnn = float(np.std(ibis_ms))
            return {"rmssd": rmssd, "sdnn": sdnn}
        except Exception:
            return {}

    def process_frame(self, frame_bgr, frame_timestamp=None, draw_hud=True):
        """
        Executes real-time or offline video-stream inference on a single frame:
        Updates sliding buffer, runs facial & open-rppg models, fuses all 3 signals,
        and optionally overlays the heads-up display.
        """
        wall_t0 = time.time()
        t_stream = float(frame_timestamp) if frame_timestamp is not None else wall_t0
        self._has_processed_frames = True
        h, w = frame_bgr.shape[:2]

        # 0. Feed frame to open-rppg (expects RGB uint8)
        if self._rppg_active:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            self.rppg_model.update_frame(frame_rgb, ts=t_stream)

        # 1. Detect & Crop Face
        (x, y, fw, fh), face_detected = self.detect_face(frame_bgr)
        pad_x = int(fw * 0.08)
        pad_y = int(fh * 0.08)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + fw + pad_x)
        y2 = min(h, y + fh + pad_y)
        face_crop = frame_bgr[y1:y2, x1:x2]

        if face_crop.size == 0:
            face_crop = cv2.resize(frame_bgr, (224, 224))

        # 2. Extract Frame Features
        face_tensor = self.preprocess_face(face_crop)
        with torch.no_grad():
            feat = self.encoder(face_tensor)  # [1, 1280]
            emotion_logits = self.phase2_model.classifier(feat)
            emotion_probs = torch.softmax(emotion_logits, dim=1).cpu().numpy()[0]
            emotion_idx = int(np.argmax(emotion_probs))
            emotion_name = RAFDB_IDX_TO_NAME.get(emotion_idx, "Neutral")
            emotion_conf = float(emotion_probs[emotion_idx])

        # 3. Update Rolling Feature Buffers at ~6 FPS (matches Phase 3 training cadence)
        feat_cpu = feat.squeeze(0).cpu()
        if len(self.feature_buffer) == 0 or (t_stream - self._last_facial_sample_ts >= self._facial_sample_interval):
            self._last_facial_sample_ts = t_stream
            self.feature_buffer.append(feat_cpu)
            self.macro_feature_buffer.append(feat_cpu)

        # Build micro sequence tensor [1, micro_w, 1280]
        micro_list = list(self.feature_buffer)
        while len(micro_list) < self.micro_window_size:
            micro_list.append(micro_list[-1])
        micro_tensor = torch.stack(micro_list, dim=0).unsqueeze(0).to(self.device)

        # 4. Facial Temporal Stress Inference (untouched facial stress head)
        with torch.no_grad():
            if self.is_two_stream:
                macro_list = list(self.macro_feature_buffer)
                indices = np.linspace(0, len(macro_list) - 1, self.macro_window_size).astype(int)
                macro_sampled = [macro_list[i] for i in indices]
                macro_tensor = torch.stack(macro_sampled, dim=0).unsqueeze(0).to(self.device)
                out = self.temporal_gru(micro_tensor, macro_tensor)
            else:
                out = self.temporal_gru(micro_tensor)
            stress_logits = out[0]
            raw_stress = float(torch.softmax(stress_logits, dim=1)[0, 1].cpu().item())

        # 5. Temporal Smoothing & open-rppg Telemetry Update
        self.smooth_buffer.append(raw_stress)
        smoothed_stress = float(np.mean(self.smooth_buffer))

        if self._last_rppg_query_ts is None:
            self._last_rppg_query_ts = t_stream

        if self._rppg_active and (t_stream - self._last_rppg_query_ts >= 0.5):
            # In offline video evaluation, allow open-rppg worker thread to catch up to video time.
            if frame_timestamp is not None:
                wait_deadline = time.time() + 0.5
                while self.rppg_model.now < (t_stream - 0.35) and time.time() < wait_deadline:
                    time.sleep(0.01)

            if self.rppg_model.has_signal:
                self._last_rppg_query_ts = t_stream
                # Query HR & SQI without HRV first so HeartPy spline errors never wipe out HR/SQI.
                rppg_res = self.rppg_model.hr(start=-15, end=None, return_hrv=False)
                if rppg_res is not None:
                    sqi_val = rppg_res.get("SQI")
                    if sqi_val is not None and np.isfinite(sqi_val):
                        self.latest_sqi = float(sqi_val)
                    self._update_hr_robust(rppg_res.get("hr"), self.latest_sqi)

                bvp_wave, _ = self.rppg_model.bvp(start=-15, end=None)
                if len(bvp_wave) > 0:
                    self.bvp_history.clear()
                    self.bvp_history.extend([float(v) for v in bvp_wave[-80:]])

                # Prefer open-rppg HRV when SQI > 0.5, otherwise fall back to BVP peak HRV.
                hrv_val = {}
                if self.latest_sqi is not None and self.latest_sqi > 0.5:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        hrv_res = self.rppg_model.hr(start=-15, end=None, return_hrv=True)
                    if hrv_res and isinstance(hrv_res.get("hrv"), dict):
                        hrv_val = hrv_res["hrv"]
                if not hrv_val and len(bvp_wave) >= 90:
                    hrv_val = self._estimate_hrv_from_bvp(bvp_wave, fs=float(getattr(self.rppg_model, "fps", 30.0)))
                if hrv_val:
                    self.latest_hrv = hrv_val

        latency_ms = (time.time() - wall_t0) * 1000.0

        # 5b. 3-Input Multimodal Stress Fusion (Facial + HB + BVP/HRV)
        fusion = self.fusion_engine.fuse(
            facial_stress_prob=smoothed_stress,
            emotion=emotion_name,
            emotion_conf=emotion_conf,
            hr_bpm=self.latest_hr_bpm,
            hrv=self.latest_hrv,
            sqi=self.latest_sqi,
        )

        # 6. Render Heads-Up Display (HUD)
        annotated_frame = None
        if draw_hud:
            annotated_frame = self.render_hud(
                frame_bgr=frame_bgr,
                bbox=(x1, y1, x2 - x1, y2 - y1),
                emotion=emotion_name,
                emotion_conf=emotion_conf,
                facial_stress_prob=smoothed_stress,
                fusion=fusion,
                heart_rate=self.latest_hr_bpm,
                sqi=self.latest_sqi,
                hrv=self.latest_hrv,
                latency_ms=latency_ms,
                face_detected=face_detected
            )

        return annotated_frame, {
            "verdict": fusion["verdict"],
            "is_stressed": fusion["is_stressed"],
            "combined_stress_prob": fusion["combined_score"],
            "mode_label": fusion["mode_label"],
            "active_signals_count": fusion["active_signals_count"],
            "emotion": emotion_name,
            "emotion_conf": emotion_conf,
            "facial_stress_prob": smoothed_stress,
            "stress_prob": smoothed_stress,
            "raw_stress": raw_stress,
            "facial_score": fusion["facial_score"],
            "hr_score": fusion["hr_score"],
            "bvp_hrv_score": fusion["bvp_hrv_score"],
            "heart_rate_bpm": self.latest_hr_bpm,
            "sqi": self.latest_sqi,
            "hrv": self.latest_hrv,
            "bvp_ready": len(self.bvp_history) > 5,
            "latency_ms": latency_ms,
            "bbox": [x1, y1, x2 - x1, y2 - y1]
        }

    def render_hud(self, frame_bgr, bbox, emotion, emotion_conf, facial_stress_prob, fusion, heart_rate, sqi, hrv, latency_ms, face_detected):
        """Draws a heads-up display with the 3-signal Stress/Not-Stressed verdict, inputs, and BVP pulse."""
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        x, y, bw, bh = bbox

        is_stressed = fusion["is_stressed"]
        combined_prob = fusion["combined_score"]
        verdict = fusion["verdict"]
        color = (0, 0, 230) if is_stressed else (0, 200, 0)

        # Face Bounding Box
        box_thickness = 2 if face_detected else 1
        box_color = color if face_detected else (100, 100, 100)
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), box_color, box_thickness)

        # Top Information Banner Overlay
        banner_h = 98
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)

        # 1. Final 3-Signal Verdict Badge
        cv2.putText(vis, f"RESULT: {verdict}", (15, 28), cv2.FONT_HERSHEY_DUPLEX, 0.72, color, 2)

        # 2. Input 1 — Facial Emotion + Calibrated Facial Stress
        cv2.putText(
            vis,
            f"1. FACIAL: {emotion} ({emotion_conf*100:.0f}%) | Facial: {fusion['facial_score']*100:.0f}%",
            (15, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (225, 225, 225),
            1,
        )

        # 3. Inputs 2 & 3 — HB (BPM) & BVP/HRV (RMSSD) from open-rppg
        hb_str = f"{heart_rate:.1f} BPM" if heart_rate is not None else "buffering"
        rmssd_val = hrv.get("rmssd") if isinstance(hrv, dict) else None
        if rmssd_val is not None:
            bvp_str = f"RMSSD {rmssd_val:.0f}ms"
        elif sqi is not None:
            bvp_str = f"SQI {sqi:.2f}"
        else:
            bvp_str = "buffering"

        phys_color = (0, 220, 255) if heart_rate is not None else (170, 170, 170)
        cv2.putText(
            vis,
            f"2. HB: {hb_str}  |  3. BVP/HRV: {bvp_str}",
            (15, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            phys_color,
            1,
        )

        # 4. Real-Time FPS / Latency
        fps = 1000.0 / max(latency_ms, 1e-3)
        cv2.putText(vis, f"{fps:.1f} FPS | {latency_ms:.1f}ms", (max(w - 210, 10), 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 185, 185), 1)

        # 5. Combined Stress Meter Gauge (Progress Bar)
        meter_w = min(220, max(140, w // 3))
        meter_x, meter_y, meter_h = max(w - meter_w - 15, 10), 38, 18
        cv2.rectangle(vis, (meter_x, meter_y), (meter_x + meter_w, meter_y + meter_h), (60, 60, 60), -1)
        fill_w = int(meter_w * min(max(combined_prob, 0.0), 1.0))
        cv2.rectangle(vis, (meter_x, meter_y), (meter_x + fill_w, meter_y + meter_h), color, -1)
        cv2.rectangle(vis, (meter_x, meter_y), (meter_x + meter_w, meter_y + meter_h), (200, 200, 200), 1)
        cv2.putText(vis, f"Combined: {combined_prob*100:.1f}%", (meter_x + 12, meter_y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)

        # 6. Active Signals Mode Indicator
        mode_color = (0, 230, 140) if fusion["active_signals_count"] == 3 else (0, 200, 255)
        cv2.putText(vis, fusion["mode_label"], (meter_x, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.39, mode_color, 1)

        # 6. Mini Blood Volume Pulse (BVP) Oscilloscope Box (Bottom Right)
        if len(self.bvp_history) > 5:
            box_w, box_h = 220, 65
            bx1, by1 = w - box_w - 15, h - box_h - 15
            bx2, by2 = w - 15, h - 15
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), (25, 25, 25), -1)
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), (100, 100, 100), 1)
            cv2.putText(vis, "rPPG BVP PULSE", (bx1 + 8, by1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 120), 1)

            pts = []
            hist = list(self.bvp_history)
            h_min, h_max = min(hist), max(hist)
            h_range = max(h_max - h_min, 1e-4)

            for idx, val in enumerate(hist):
                px = bx1 + int((idx / (len(hist) - 1)) * (box_w - 16)) + 8
                norm_y = (val - h_min) / h_range
                py = by2 - int(norm_y * (box_h - 26)) - 6
                pts.append((px, py))

            for i in range(1, len(pts)):
                cv2.line(vis, pts[i - 1], pts[i], (0, 255, 120), 2)

        return vis


def run_realtime_webcam(camera_id=0):
    """Launches live webcam inference window."""
    print("=" * 65)
    print("  Phase 4: Live Tri-Objective Multi-Task Webcam Stress Inference")
    print(f"  Camera Index : {camera_id}")
    print("  Press 'q' or 'ESC' to quit.")
    print("=" * 65)

    pipeline = RealtimeTemporalStressPipeline(window_size=10, smooth_k=3)
    cap = cv2.VideoCapture(int(camera_id))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_id}. Please check connection.")

    window_title = "Affective Stress + open-rppg HUD (Stress + HR + BVP)"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARN] Empty frame captured.")
                time.sleep(0.03)
                continue

            annotated_frame, telemetry = pipeline.process_frame(frame)
            cv2.imshow(window_title, annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                print("[INFO] User terminated session.")
                break
    finally:
        pipeline.close()
        cap.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 4: Real-Time Temporal Stress Inference")
    parser.add_argument("--webcam", nargs="?", const=0, default=None, help="Launch live webcam (e.g. --webcam or --webcam 0)")
    parser.add_argument("--sequence", type=str, default=None, help="Path to sequence directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.webcam is not None:
        run_realtime_webcam(camera_id=args.webcam)
    else:
        print("Please specify --webcam or --sequence to run inference.")
