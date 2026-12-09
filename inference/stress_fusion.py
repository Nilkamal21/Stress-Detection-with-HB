"""
inference/stress_fusion.py
Zero-training 3-input decision-level stress fusion engine with adaptive personal baseline.

Combines three independent signals without modifying or retraining any neural network:
1. Facial Affect & Facial Stress (from untouched Phase 2 + Phase 3 facial models)
2. Heart Beat / Heart Rate in BPM (from prebuilt open-rppg)
3. BVP / HRV metrics (RMSSD, LF/HF, SDNN, and SQI from prebuilt open-rppg)
"""

from collections import deque
import math
import numpy as np


# Modest emotion modulation applied proportionally to emotion confidence.
EMOTION_STRESS_MODIFIERS = {
    "Fear": 0.14,
    "Anger": 0.12,
    "Disgust": 0.10,
    "Sadness": 0.06,
    "Surprise": 0.02,
    "Neutral": -0.08,
    "Happiness": -0.22,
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
    binary verdict ('STRESSED' vs 'NOT STRESSED') using an adaptive personal
    resting baseline so individual HR/HRV differences are respected.
    """

    def __init__(
        self,
        facial_weight=0.30,
        hr_weight=0.45,
        bvp_hrv_weight=0.25,
        decision_threshold=0.45,
        hr_delta_scale_bpm=10.0,
        hr_abs_calm_bpm=75.0,
        hr_abs_stress_bpm=108.0,
        rmssd_calm_ms=42.0,
        rmssd_stress_ms=15.0,
        baseline_samples_needed=40,
        min_sqi_threshold=0.08,
        smooth_k=3,
    ):
        self.facial_weight = facial_weight
        self.hr_weight = hr_weight
        self.bvp_hrv_weight = bvp_hrv_weight
        self.decision_threshold = decision_threshold
        self.hr_delta_scale_bpm = hr_delta_scale_bpm
        self.hr_abs_calm_bpm = hr_abs_calm_bpm
        self.hr_abs_stress_bpm = hr_abs_stress_bpm
        self.rmssd_calm_ms = rmssd_calm_ms
        self.rmssd_stress_ms = rmssd_stress_ms
        self.baseline_samples_needed = max(3, int(baseline_samples_needed))
        self.min_sqi_threshold = min_sqi_threshold
        self._score_buffer = deque(maxlen=max(1, int(smooth_k)))
        self._hr_baseline_samples = []
        self._rmssd_baseline_samples = []
        self.hr_baseline = None
        self.rmssd_baseline = None
        self.baseline_locked = False

    def reset(self, keep_baseline=False):
        """Clears rolling fusion buffers (and optionally keeps personal resting baseline)."""
        self._score_buffer.clear()
        if not keep_baseline:
            self._hr_baseline_samples.clear()
            self._rmssd_baseline_samples.clear()
            self.hr_baseline = None
            self.rmssd_baseline = None
            self.baseline_locked = False

    def set_resting_baseline(self, hr_baseline=None, rmssd_baseline=None, lock=True):
        """Explicitly sets and optionally locks calibrated resting HR / RMSSD baselines."""
        if _is_valid_number(hr_baseline):
            self.hr_baseline = float(hr_baseline)
        if _is_valid_number(rmssd_baseline):
            self.rmssd_baseline = float(rmssd_baseline)
        self.baseline_locked = bool(lock)

    def _update_baselines(self, hr_bpm=None, hrv=None):
        """Captures an adaptive personal resting baseline during the initial calm window."""
        if self.baseline_locked:
            return

        if _is_valid_number(hr_bpm) and len(self._hr_baseline_samples) < self.baseline_samples_needed:
            self._hr_baseline_samples.append(float(hr_bpm))
            if len(self._hr_baseline_samples) >= 4:
                self.hr_baseline = float(np.percentile(self._hr_baseline_samples, 35))

        if isinstance(hrv, dict) and _is_valid_number(hrv.get("rmssd")):
            if len(self._rmssd_baseline_samples) < self.baseline_samples_needed:
                self._rmssd_baseline_samples.append(float(hrv["rmssd"]))
                if len(self._rmssd_baseline_samples) >= 4:
                    self.rmssd_baseline = float(np.percentile(self._rmssd_baseline_samples, 65))

    def compute_facial_score(self, facial_stress_prob, emotion="Neutral", emotion_conf=0.0):
        """
        Maps raw facial temporal probability around its operating region and
        modulates gently by detected emotion without suppressing concentrated faces.
        """
        raw = _clamp01(float(facial_stress_prob))
        calibrated = _clamp01((raw - 0.35) / 0.55)
        modifier = EMOTION_STRESS_MODIFIERS.get(emotion, 0.0)
        conf = _clamp01(float(emotion_conf))
        return _clamp01(calibrated + modifier * conf)

    def compute_hr_score(self, hr_bpm):
        """
        Maps Heart Rate (BPM) to [0, 1] using both personal resting-baseline delta
        (primary) and absolute BPM arousal (secondary).
        """
        if not _is_valid_number(hr_bpm):
            return None
        hr = float(hr_bpm)
        abs_span = max(self.hr_abs_stress_bpm - self.hr_abs_calm_bpm, 1e-6)
        abs_score = _clamp01((hr - self.hr_abs_calm_bpm) / abs_span)

        if self.hr_baseline is not None:
            delta_hr = hr - self.hr_baseline
            delta_score = _clamp01(delta_hr / max(self.hr_delta_scale_bpm, 1e-6))
            return 0.80 * delta_score + 0.20 * abs_score
        return abs_score

    def compute_bvp_hrv_score(self, hrv, hr_score=None):
        """
        Maps BVP-derived HRV (RMSSD drop vs baseline, absolute RMSSD, LF/HF)
        to a [0, 1] sympathetic stress score.
        """
        if not isinstance(hrv, dict) or not hrv:
            return None

        rmssd = hrv.get("rmssd")
        lf_hf = hrv.get("LF/HF")
        sdnn = hrv.get("sdnn")

        rmssd_score = None
        if _is_valid_number(rmssd):
            rmssd_val = float(rmssd)
            abs_span = max(self.rmssd_calm_ms - self.rmssd_stress_ms, 1e-6)
            abs_rmssd = _clamp01((self.rmssd_calm_ms - rmssd_val) / abs_span)
            # Without elevated HR delta, steady 30Hz resting pulses often yield small
            # absolute RMSSD; rely primarily on drop vs personal baseline.
            if self.rmssd_baseline is not None:
                drop_scale = max(self.rmssd_baseline * 0.40, 6.0)
                delta_rmssd = _clamp01((self.rmssd_baseline - rmssd_val) / drop_scale)
                rmssd_score = 0.75 * delta_rmssd + 0.25 * abs_rmssd
            else:
                rmssd_score = abs_rmssd * (0.40 if (hr_score is not None and hr_score < 0.25) else 1.0)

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
            return _clamp01((45.0 - float(sdnn)) / 30.0) * 0.5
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
        phys_quality = max(0.55, min(1.0, sqi_factor / 0.40))

        if sqi_ok and float(sqi_factor) >= 0.20:
            self._update_baselines(hr_bpm=hr_bpm, hrv=hrv)

        hr_score = self.compute_hr_score(hr_bpm) if sqi_ok else None
        bvp_hrv_score = self.compute_bvp_hrv_score(hrv, hr_score=hr_score) if sqi_ok else None

        weighted_sum = self.facial_weight * facial_score
        total_weight = self.facial_weight
        active_count = 1
        phys_sum = 0.0
        phys_weight = 0.0

        if hr_score is not None:
            w_hr = self.hr_weight * phys_quality
            weighted_sum += w_hr * hr_score
            total_weight += w_hr
            phys_sum += w_hr * hr_score
            phys_weight += w_hr
            active_count += 1

        if bvp_hrv_score is not None:
            w_bvp = self.bvp_hrv_weight * phys_quality
            weighted_sum += w_bvp * bvp_hrv_score
            total_weight += w_bvp
            phys_sum += w_bvp * bvp_hrv_score
            phys_weight += w_bvp
            active_count += 1

        raw_combined = _clamp01(weighted_sum / max(total_weight, 1e-6))

        # Prevent neutral speaking expressions from vetoing clear sympathetic HR/HRV arousal.
        if hr_score is not None and hr_score >= 0.50 and phys_weight > 0:
            phys_joint = _clamp01(phys_sum / phys_weight)
            raw_combined = max(raw_combined, _clamp01(0.75 * phys_joint + 0.25 * facial_score))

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
