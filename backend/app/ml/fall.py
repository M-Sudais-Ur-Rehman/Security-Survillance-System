"""Multi-stage wearable fall detector on the canonical 50 Hz stream (acc in g, gyro in rad/s).

A fall is accepted only when an impact is followed by evidence that the wearer ended up in a
different posture or motionless, which removes most false alarms from jumps, stamping, sitting
down hard or dropping into a chair:

  1. free fall   : |a| < FREEFALL_G for >= 60 ms (optional, raises confidence)
  2. impact      : |a| peak > IMPACT_G (after free fall) or > IMPACT_NOFF_G (without)
  3. wait POST_S : then compare gravity direction before vs after the impact
  4. decision    : orientation change >= ORIENT_DEG or post-impact stillness, plus a score
                   from peak g, free fall, gyro peak and (optionally) the HAR model's p(fall)

The decision is made ~2.5 s after the impact, which also gives the camera time to see the fall
so the fusion engine can cross-confirm it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .imu_signal import TARGET_HZ, angle_deg, gravity_vector

FREEFALL_G = 0.6
IMPACT_G = 2.3
IMPACT_NOFF_G = 3.0
ORIENT_DEG = 40.0
STILL_STD_G = 0.06
POST_S = 2.5
COOLDOWN_S = 8.0
SCORE_THRESHOLD = 0.6
DROP_FREEFALL_G = 0.12
DROP_STILL_STD_G = 0.02


@dataclass
class FallCandidate:
    t_impact: float
    peak_g: float
    freefall_ms: float
    freefall_min_g: float = 1.0


@dataclass
class FallResult:
    t: float
    confidence: float
    data: dict
    kind: str = "fall"  # fall | device_drop


class FallDetector:
    def __init__(self, hz: float = TARGET_HZ) -> None:
        self.hz = hz
        self.low_run = 0  # consecutive samples in free fall
        self.low_min = 9.0
        self.last_freefall_end: tuple[float, float, float] | None = None  # (t, duration_ms, min_g)
        self.candidate: FallCandidate | None = None
        self.last_fall_t = -1e9

    def process(self, t: np.ndarray, acc: np.ndarray, gyro: np.ndarray, hist_t: np.ndarray, hist_acc: np.ndarray,
                hist_gyro: np.ndarray, p_fall: float = 0.0) -> list[FallResult]:
        """Feed newly appended samples (t[k], acc[k,3], gyro[k,3]).

        hist_* is the whole retained stream (including the new samples); it is used to look back
        before / after an impact.
        """
        out: list[FallResult] = []
        svm = np.linalg.norm(acc, axis=1)
        for k in range(len(t)):
            tk, a = float(t[k]), float(svm[k])
            if a < FREEFALL_G:
                self.low_run += 1
                self.low_min = min(self.low_min, a)
            else:
                if self.low_run >= int(0.06 * self.hz):
                    self.last_freefall_end = (tk, self.low_run * 1000.0 / self.hz, self.low_min)
                self.low_run, self.low_min = 0, 9.0
            if self.candidate is None and tk - self.last_fall_t > COOLDOWN_S:
                ff = self.last_freefall_end if (self.last_freefall_end and tk - self.last_freefall_end[0] < 1.0) else None
                if a > (IMPACT_G if ff else IMPACT_NOFF_G):
                    self.candidate = FallCandidate(tk, a, ff[1] if ff else 0.0, ff[2] if ff else 1.0)
            elif self.candidate is not None and tk - self.candidate.t_impact < 0.4 and a > self.candidate.peak_g:
                self.candidate.peak_g = a  # track the true peak of the impact burst
        if self.candidate is not None and len(t) and float(t[-1]) - self.candidate.t_impact >= POST_S:
            res = self._decide(hist_t, hist_acc, hist_gyro, p_fall)
            self.candidate = None
            if res:
                self.last_fall_t = res.t
                out.append(res)
        return out

    def _decide(self, ts: np.ndarray, acc: np.ndarray, gyro: np.ndarray, p_fall: float) -> FallResult | None:
        c = self.candidate
        hz = self.hz
        i = int(np.searchsorted(ts, c.t_impact))
        pre = acc[max(0, i - int(2.0 * hz)): max(0, i - int(0.8 * hz))]
        post = acc[i + int(1.0 * hz): i + int(POST_S * hz)]
        if len(post) < int(0.5 * hz):
            return None
        g_post = gravity_vector(post)
        orient = angle_deg(gravity_vector(pre), g_post) if len(pre) >= int(0.3 * hz) else 0.0
        post_std = float(np.std(np.linalg.norm(post, axis=1)))
        still = post_std < STILL_STD_G
        gwin = gyro[max(0, i - int(0.5 * hz)): i + int(0.5 * hz)]
        gyro_peak = float(np.max(np.linalg.norm(gwin, axis=1))) if len(gwin) else 0.0

        data = {"peak_g": round(c.peak_g, 2), "freefall_ms": round(c.freefall_ms), "orientation_change_deg": round(orient, 1),
                "post_std_g": round(post_std, 3), "gyro_peak_rad_s": round(gyro_peak, 2), "model_p_fall": round(p_fall, 2)}
        if orient < ORIENT_DEG and not still:
            return None  # impact but same posture and still moving: jump / stamp / bump
        # A phone dropped on its own is in true free fall (~0 g, a body never is) and then lies
        # perfectly still (only sensor noise, no breathing or micro-movement).
        if c.freefall_min_g < DROP_FREEFALL_G and c.freefall_ms >= 150 and post_std < DROP_STILL_STD_G:
            return FallResult(c.t_impact, 0.8, data, kind="device_drop")
        score = 0.30
        score += min(0.25, (c.peak_g - IMPACT_G) / 4.0 + 0.1)
        score += 0.15 if c.freefall_ms > 0 else 0.0
        score += 0.20 * min(1.0, orient / 75.0)
        score += 0.15 if still else 0.0
        score += 0.10 if gyro_peak > 3.0 else 0.0
        score += 0.25 * p_fall
        if orient < ORIENT_DEG:
            score -= 0.25  # still but no posture change (e.g. phone put down hard): be conservative
        conf = float(min(0.99, score))
        if conf < SCORE_THRESHOLD:
            return None
        return FallResult(c.t_impact, conf, data)
