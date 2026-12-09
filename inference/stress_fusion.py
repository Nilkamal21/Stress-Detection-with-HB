"""
inference/stress_fusion.py
Zero-training 3-input decision-level stress fusion engine.

Combines three independent signals without modifying or retraining any neural network:
1. Facial Affect & Facial Stress (from untouched Phase 2 + Phase 3 facial models)
2. Heart Beat / Heart Rate in BPM (from prebuilt open-rppg)
3. BVP / HRV metrics (RMSSD, LF/HF, and SQI from prebuilt open-rppg)
"""

from collections import deque
import math
import numpy as np


# Emotion adjustment applied proportionally to emotion confidence.
# Helps suppress false positives from resting Neutral/Happy webcam faces.
EMOTION_STRESS_MODIFIERS = {
    "Fear": 0.25,
    "Anger": 0.20,
    "Disgust": 0.15,
    "Sadness": 0.10,
    "Surprise": 0.00,
    "Neutral": -0.22,
    "Happiness": -0.30,
}


def _clamp01(value):
    return float(max(0.0, min(1.0, value)))


def _is_valid_number(value):
    return (
        value is not None
        and isinstance(value, (int, float, np.floating, np.integer))
        and math.isfinite(float(value))
    )


class StressFusionEngine:
    """
    Combines Facial Emotion/Stress, Heart Beat (BPM), and BVP/HRV into a final
    binary verdict ('STRESSED' vs 'NOT STRESSED') with false-positive calibration
    and graceful fallback while open-rppg is buffering.
    """

    def __init__(
        self,
        facial_weight=0.34,
        hr_weight=0.33,
        bvp_hrv_weight=0.33,
        decision_threshold=0.55,
        hr_calm_bpm=82.0,
        hr_stress_bpm=112.0,
        rmssd_calm_ms=45.0,
        rmssd_stress_ms=15.0,
        min_sqi_threshold=0.15,
        smooth_k=3,
    ):
        self.facial_weight = facial_weight
        self.hr_weight = hr_weight
        self.bvp_hrv_weight = bvp_hrv_weight
        self.decision_threshold = decision_threshold
        self.hr_calm_bpm = hr_calm_bpm
        self.hr_stress_bpm = hr_stress_bpm
        self.rmssd_calm_ms = rmssd_calm_ms
        self.rmssd_stress_ms = rmssd_stress_ms
        self.min_sqi_threshold = min_sqi_threshold
        self._score_buffer = deque(maxlen=max(1, int(smooth_k)))

    def reset(self):
        """Clears the rolling fusion score buffer between videos/subjects."""
        self._score_buffer.clear()

    def compute_facial_score(self, facial_stress_prob, emotion="Neutral", emotion_conf=0.0):
        """
        Calibrates the raw facial temporal probability (which fires high on
        live 30 FPS webcam resting faces) and modulates it with detected emotion.
        """
        raw = _clamp01(float(facial_stress_prob))
        # Calibrate deadzone around 0.50 operating point and scale max raw contribution
        # so resting Neutral/Happy faces stay in a realistic calm range.
        calibrated = 0.75 * (_clamp01((raw - 0.50) / 0.50) ** 1.6)
        modifier = EMOTION_STRESS_MODIFIERS.get(emotion, 0.0)
        conf = _clamp01(float(emotion_conf))
        return _clamp01(calibrated + modifier * conf)

    def compute_hr_score(self, hr_bpm):
        """Maps Heart Rate (BPM) to a [0, 1] arousal score, or None if unavailable."""
        if not _is_valid_number(hr_bpm):
            return None
        span = max(self.hr_stress_bpm - self.hr_calm_bpm, 1e-6)
        return _clamp01((float(hr_bpm) - self.hr_calm_bpm) / span)

    def compute_bvp_hrv_score(self, hrv, hr_bpm=None):
        """
        Maps BVP-derived HRV (RMSSD, LF/HF) to a [0, 1] stress score, or None.
        Guards against steady resting webcam pulses (low RMSSD at calm HR) being
        misclassified as high stress.
        """
        if not isinstance(hrv, dict) or not hrv:
            return None

        rmssd = hrv.get("rmssd")
        lf_hf = hrv.get("LF/HF")
        sdnn = hrv.get("sdnn")

        rmssd_score = None
        if _is_valid_number(rmssd):
            span = max(self.rmssd_calm_ms - self.rmssd_stress_ms, 1e-6)
            rmssd_score = _clamp01((self.rmssd_calm_ms - float(rmssd)) / span)
            # A steady resting pulse (<88 BPM) naturally has regular beats in 30Hz rPPG;
            # cap low-RMSSD penalty unless heart rate itself shows sympathetic arousal.
            if _is_valid_number(hr_bpm) and float(hr_bpm) < 88.0:
                rmssd_score = min(rmssd_score, 0.20)

        lf_hf_score = None
        if _is_valid_number(lf_hf):
            lf_hf_score = _clamp01((float(lf_hf) - 1.0) / 2.0)

        if rmssd_score is not None and lf_hf_score is not None:
            return 0.65 * rmssd_score + 0.35 * lf_hf_score
        if rmssd_score is not None:
            return rmssd_score
        if lf_hf_score is not None:
            return lf_hf_score

        if _is_valid_number(sdnn):
            sdnn_score = _clamp01((50.0 - float(sdnn)) / 35.0)
            if _is_valid_number(hr_bpm) and float(hr_bpm) < 88.0:
                sdnn_score = min(sdnn_score, 0.20)
            return sdnn_score
        return None

    def fuse(self, facial_stress_prob, emotion="Neutral", emotion_conf=0.0, hr_bpm=None, hrv=None, sqi=None):
        """
        Fuses all available modalities into a final stress score and binary verdict.

        Returns:
            dict with keys:
                combined_score, raw_combined_score, is_stressed, verdict,
                facial_score, hr_score, bvp_hrv_score,
                active_signals_count, mode_label
        """
        facial_score = self.compute_facial_score(facial_stress_prob, emotion, emotion_conf)

        sqi_ok = (not _is_valid_number(sqi)) or (float(sqi) >= self.min_sqi_threshold)
        sqi_factor = _clamp01(float(sqi)) if _is_valid_number(sqi) else 1.0
        phys_quality = max(0.45, sqi_factor)

        hr_score = self.compute_hr_score(hr_bpm) if sqi_ok else None
        bvp_hrv_score = self.compute_bvp_hrv_score(hrv, hr_bpm=hr_bpm) if sqi_ok else None

        weighted_sum = self.facial_weight * facial_score
        total_weight = self.facial_weight
        active_count = 1

        if hr_score is not None:
            w_hr = self.hr_weight * phys_quality
            weighted_sum += w_hr * hr_score
            total_weight += w_hr
            active_count += 1

        if bvp_hrv_score is not None:
            w_bvp = self.bvp_hrv_weight * phys_quality
            weighted_sum += w_bvp * bvp_hrv_score
            total_weight += w_bvp
            active_count += 1

        raw_combined = _clamp01(weighted_sum / max(total_weight, 1e-6))

        # Physiological confirmation guard:
        # When heart rate and BVP/HRV both indicate calm physiology, prevent an
        # uncalibrated facial score from triggering STRESSED on its own.
        if hr_score is not None and hr_score < 0.20:
            if bvp_hrv_score is None or bvp_hrv_score < 0.35:
                raw_combined = min(raw_combined, 0.45)

        self._score_buffer.append(raw_combined)
        combined_score = float(np.mean(self._score_buffer))

        is_stressed = combined_score >= self.decision_threshold
        verdict = "STRESSED" if is_stressed else "NOT STRESSED"

        if active_count == 3:
            mode_label = "3/3 SIGNALS (FACIAL+HB+BVP)"
        elif active_count == 2:
            second = "HB" if hr_score is not None else "BVP"
            mode_label = f"2/3 SIGNALS (FACIAL+{second})"
        else:
            mode_label = "1/3 SIGNALS (BUFFERING HB/BVP)"

        return {
            "combined_score": combined_score,
            "raw_combined_score": raw_combined,
            "is_stressed": bool(is_stressed),
            "verdict": verdict,
            "facial_score": facial_score,
            "hr_score": hr_score,
            "bvp_hrv_score": bvp_hrv_score,
            "active_signals_count": active_count,
            "mode_label": mode_label,
        }
