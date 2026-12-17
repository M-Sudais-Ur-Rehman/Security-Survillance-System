"""Per-track keypoint pre-processing, between pose estimation and everything that reads keypoints.

* One Euro filter (Casiez et al., CHI 2012) on every joint: strong smoothing while a joint is still, little
  lag while it moves fast. Frame-to-frame jitter of a few pixels was enough to fake punches, flip postures
  and trigger falls.
* Gap filling: a joint that drops out for a moment (motion blur, an arm crossing a knee) keeps its last
  filtered position, carried along with the hips, for up to GAP_SECONDS, with its confidence decayed.
  Postures no longer flip between "person" and "sitting" each time a knee flickers.
Box, track and everything else are untouched.
"""
from __future__ import annotations

import math

import numpy as np

from .types import L_HIP, R_HIP, Detection

GAP_SECONDS = 0.5
MIN_VIS = 0.4          # below this a joint counts as missing (same as the rules)
FILLED_VIS = 0.45      # confidence given to a carried-over joint (just above MIN_VIS, so it is used)
TRACK_TTL = 3.0


class _OneEuro:
    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: np.ndarray | None = None
        self.dx: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, dt: float, valid: np.ndarray) -> np.ndarray:
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x
        dt = max(dt, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = np.where(valid[:, None], a_d * dx + (1 - a_d) * self.dx, self.dx)
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.dx, axis=1, keepdims=True)
        a = self._alpha(cutoff, dt)
        out = a * x + (1 - a) * self.x
        self.x = np.where(valid[:, None], out, self.x)  # missing joints keep their last state
        return self.x


class KeypointFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01) -> None:
        """min_cutoff in Hz (lower = smoother when still); beta per (px/s): higher = less lag when moving.
        Scaled by the person's height so the same settings suit near and far people."""
        self.min_cutoff, self.beta = min_cutoff, beta
        self.tracks: dict[int, dict] = {}

    def __call__(self, dets: list[Detection], now: float) -> None:
        for d in dets:
            kp = d.keypoints
            if kp is None or d.source != "body":
                continue
            st = self.tracks.get(d.track_id)
            h = max(d.height, 1.0)
            if st is None:
                st = {"f": _OneEuro(self.min_cutoff, self.beta * 200.0 / h), "t": now,
                      "seen": np.full(17, -1e9), "hip": None}
                self.tracks[d.track_id] = st
            dt = now - st["t"]
            st["t"] = now
            kp = kp.astype(np.float32).copy()
            vis = kp[:, 2] >= MIN_VIS
            hip = _hip(kp, vis)
            # gap filling: carry recently seen joints along with the hips
            f = st["f"]
            if f.x is not None:
                shift = (hip - st["hip"]) if hip is not None and st["hip"] is not None else np.zeros(2, np.float32)
                recent = (~vis) & (now - st["seen"] <= GAP_SECONDS)
                if recent.any():
                    kp[recent, :2] = f.x[recent] + shift
                    kp[recent, 2] = FILLED_VIS
            st["seen"][vis] = now
            if hip is not None:
                st["hip"] = hip
            valid = kp[:, 2] >= MIN_VIS
            kp[:, :2] = f(kp[:, :2], dt, valid)
            d.keypoints = kp
        for tid in [t for t, st in self.tracks.items() if now - st["t"] > TRACK_TTL]:
            del self.tracks[tid]


def _hip(kp: np.ndarray, vis: np.ndarray) -> np.ndarray | None:
    pts = [kp[i, :2] for i in (L_HIP, R_HIP) if vis[i]]
    return np.mean(pts, axis=0) if pts else None
