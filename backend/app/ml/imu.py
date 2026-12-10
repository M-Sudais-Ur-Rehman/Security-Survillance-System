"""Wearable / phone IMU analysis for one device.

Input samples (sensor protocol): {"t": ms, "ax","ay","az": acceleration incl. gravity (m/s^2),
"gx","gy","gz": rotation rate (deg/s)}. Devices that report g or rad/s are detected automatically.

Per device we keep a uniform 50 Hz stream (imu_signal canonical units) for the last few minutes and run:
  * HAR every 0.5 s on the last 2.56 s window (learned ONNX model or heuristic fallback)
  * the multi-stage fall detector on every new sample
  * a step counter (cadence) while walking / running / on stairs
  * post-fall monitoring: no recovery within NO_RECOVERY_S -> escalation
  * for camera-only nodes: "camera_moved" tamper detection instead of activity
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .fall import FallDetector
from .har import ActivityTracker, HeuristicHAR
from .imu_signal import CHANNELS, G, LABELS, TARGET_HZ, WINDOW, gravity_vector, make_features
from .types import DetectedEvent

HISTORY_S = 600  # keep 10 min of 50 Hz signal (labelling / feedback export)
HAR_EVERY_S = 0.5
NO_RECOVERY_S = 30.0
MOTION_SERIES_HZ = 2.0  # motion-energy series used by the fusion engine
DEG2RAD = math.pi / 180


@dataclass
class ImuSnapshot:
    activity: str
    activity_conf: float
    probs: dict[str, float]
    posture: str
    steps: int
    cadence_spm: float
    acc: float  # |a| m/s^2 (latest)
    gyro: float  # |w| deg/s (latest)
    raw: dict
    model: str


def split_still(p: np.ndarray, posture: str) -> np.ndarray:
    """A still-merged model puts all still probability on "standing": hand it to the calibrated posture."""
    p = p.copy()
    still = sum(float(p[LABELS.index(k)]) for k in ("standing", "sitting", "lying"))
    for k in ("standing", "sitting", "lying"):
        p[LABELS.index(k)] = 0.0
    p[LABELS.index(posture if posture in ("standing", "sitting", "lying") else "standing")] = still
    return p


class WearableAnalyzer:
    def __init__(self, model=None, role: str = "both") -> None:
        self.model = model  # shared OnnxHAR or None
        self.heur = HeuristicHAR()
        self.role = role
        self.tracker = ActivityTracker()
        self.fall = FallDetector()
        n = int(HISTORY_S * TARGET_HZ)
        self.t = np.zeros(n)
        self.acc = np.zeros((n, 3), np.float32)
        self.gyr = np.zeros((n, 3), np.float32)
        self.n = 0  # valid samples in the ring (we shift, ring stays chronologically ordered)
        self.acc_scale: float | None = None  # multiply raw acc by this to get g
        self.gyro_scale = DEG2RAD  # deg/s -> rad/s unless detected otherwise
        self.pending: list[tuple[float, float, float, float, float, float, float]] = []
        self.last_raw: tuple | None = None
        self.next_grid_t: float | None = None
        self.last_har_t = -1e9
        self.steps = 0
        self.step_times: deque[float] = deque(maxlen=20)
        self._svm_prev = (0.0, 0.0)
        self._last_step_t = -1e9
        self.fall_open: dict | None = None  # {"t":..., "event_id":..., "escalated":bool, "ok":bool}
        self.last_moved_t = -1e9
        self.motion_series: deque[tuple[float, float]] = deque(maxlen=int(60 * MOTION_SERIES_HZ))
        self._motion_acc: list[float] = []
        self._motion_t0: float | None = None
        self.last_raw_msg: dict = {}
        self.posture = "unknown"
        self.cal_g: np.ndarray | None = None

    # ---------- configuration ----------
    def set_units(self, acc_unit: str | None = None, gyro_unit: str | None = None) -> None:
        if acc_unit:
            self.acc_scale = 1.0 if acc_unit in ("g", "G") else 1.0 / G
        if gyro_unit:
            self.gyro_scale = 1.0 if gyro_unit in ("rad/s", "rad") else DEG2RAD

    # ---------- ingest ----------
    def add(self, samples: list[dict]) -> list[DetectedEvent]:
        events: list[DetectedEvent] = []
        raw = []
        for s in samples:
            try:
                raw.append((float(s["t"]) / 1000.0, float(s.get("ax") or 0), float(s.get("ay") or 0), float(s.get("az") or 0),
                            float(s.get("gx") or 0), float(s.get("gy") or 0), float(s.get("gz") or 0)))
            except (KeyError, TypeError, ValueError):
                continue
        if not raw:
            return events
        self.last_raw_msg = samples[-1]
        if self.acc_scale is None:
            self.pending += raw
            mags = [math.sqrt(r[1] ** 2 + r[2] ** 2 + r[3] ** 2) for r in self.pending]
            if len(mags) < 20:
                return events
            # phones report m/s^2 (|a| ~ 9.8 at rest), some IMU boards report g (|a| ~ 1)
            self.acc_scale = 1.0 if float(np.median(mags)) < 3.0 else 1.0 / G
            raw, self.pending = self.pending, []
        new_t, new_a, new_g = self._resample(raw)
        if len(new_t) == 0:
            return events
        self._append(new_t, new_a, new_g)
        events += self._process(new_t, new_a, new_g)
        return events

    def _resample(self, raw: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.array(raw, np.float64)
        arr = arr[np.argsort(arr[:, 0], kind="stable")]
        if self.last_raw is not None:
            if arr[-1, 0] <= self.last_raw[0]:
                return np.empty(0), np.empty((0, 3)), np.empty((0, 3))
            arr = arr[arr[:, 0] > self.last_raw[0]]
            # a gap > 1 s (reconnect): restart the grid instead of interpolating across it
            if arr[0, 0] - self.last_raw[0] > 1.0:
                self.next_grid_t = None
            else:
                arr = np.vstack([np.array(self.last_raw)[None], arr])
        self.last_raw = tuple(arr[-1])
        if self.next_grid_t is None:
            self.next_grid_t = arr[0, 0]
        if len(arr) < 2:
            return np.empty(0), np.empty((0, 3)), np.empty((0, 3))
        grid = np.arange(self.next_grid_t, arr[-1, 0] + 1e-9, 1.0 / TARGET_HZ)
        grid = grid[grid >= arr[0, 0]]
        if len(grid) == 0:
            return np.empty(0), np.empty((0, 3)), np.empty((0, 3))
        self.next_grid_t = grid[-1] + 1.0 / TARGET_HZ
        cols = [np.interp(grid, arr[:, 0], arr[:, c]) for c in range(1, 7)]
        a = np.stack(cols[0:3], 1) * self.acc_scale
        g = np.stack(cols[3:6], 1) * self.gyro_scale
        return grid, a.astype(np.float32), g.astype(np.float32)

    def _append(self, t: np.ndarray, a: np.ndarray, g: np.ndarray) -> None:
        k, cap = len(t), len(self.t)
        if k >= cap:
            t, a, g, k = t[-cap:], a[-cap:], g[-cap:], cap
        if self.n + k > cap:
            drop = self.n + k - cap
            self.t[:self.n - drop] = self.t[drop:self.n]
            self.acc[:self.n - drop] = self.acc[drop:self.n]
            self.gyr[:self.n - drop] = self.gyr[drop:self.n]
            self.n -= drop
        self.t[self.n:self.n + k], self.acc[self.n:self.n + k], self.gyr[self.n:self.n + k] = t, a, g
        self.n += k

    # ---------- analysis ----------
    def window(self, end_t: float | None = None) -> np.ndarray | None:
        if self.n < WINDOW:
            return None
        j = self.n if end_t is None else int(np.searchsorted(self.t[:self.n], end_t, side="right"))
        if j < WINDOW:
            return None
        return make_features(self.acc[j - WINDOW:j], self.gyr[j - WINDOW:j])

    def _process(self, t: np.ndarray, a: np.ndarray, g: np.ndarray) -> list[DetectedEvent]:
        events: list[DetectedEvent] = []
        svm = np.linalg.norm(a, axis=1)
        self._motion(t, svm)
        if self.role == "camera":
            return self._tamper(t)

        p_fall = 0.0
        if t[-1] - self.last_har_t >= HAR_EVERY_S:
            x = self.window()
            if x is not None:
                self.last_har_t = float(t[-1])
                p_heur = self.heur.predict(x)
                p = p_heur
                if self.model is not None:
                    p = self.model.predict(x)
                    if getattr(self.model, "static_merged", False):
                        p = split_still(p, self.heur.posture(gravity_vector(x[0:3].T))[0])
                    else:
                        # posture is better from calibrated gravity when the model is unsure among static classes
                        p = 0.85 * p + 0.15 * p_heur
                p_fall = float(p[LABELS.index("fall")])
                self.tracker.update(p)
                self.posture = self.tracker.label if self.tracker.label in ("standing", "sitting", "lying") else "upright"
        self._count_steps(t, svm)

        for r in self.fall.process(t, a, g, self.t[:self.n], self.acc[:self.n], self.gyr[:self.n], p_fall):
            data = {**r.data, "t_impact": round(r.t, 3)}
            if r.kind == "device_drop":
                events.append(DetectedEvent("imu", "device_dropped", r.confidence, data=data))
                continue
            events.append(DetectedEvent("imu", "fall", r.confidence, data=data))
            self.fall_open = {"t": r.t, "event_id": None, "escalated": False, "ok": False, "since_still": r.t}
        events += self._post_fall(float(t[-1]))
        return events

    def _motion(self, t: np.ndarray, svm: np.ndarray) -> None:
        """Motion energy at 2 Hz (std of |a| in g), used to match wearers to camera tracks."""
        for tk, v in zip(t, svm):
            if self._motion_t0 is None:
                self._motion_t0 = float(tk)
            self._motion_acc.append(float(v))
            if tk - self._motion_t0 >= 1.0 / MOTION_SERIES_HZ:
                self.motion_series.append((float(tk), float(np.std(self._motion_acc))))
                self._motion_acc, self._motion_t0 = [], float(tk)

    def _count_steps(self, t: np.ndarray, svm: np.ndarray) -> None:
        if self.tracker.label not in ("walking", "running", "upstairs", "downstairs"):
            return
        p2, p1 = self._svm_prev
        for tk, v in zip(t, svm):
            if p1 > p2 and p1 >= v and p1 > 1.12 and tk - self._last_step_t > 0.25:
                self.steps += 1
                self._last_step_t = float(tk)
                self.step_times.append(float(tk))
            p2, p1 = p1, float(v)
        self._svm_prev = (p2, p1)

    def cadence(self) -> float:
        st = [s for s in self.step_times if self.t[self.n - 1] - s < 5.0] if self.n else []
        if len(st) < 3:
            return 0.0
        return round(60.0 * (len(st) - 1) / max(st[-1] - st[0], 1e-3), 1)

    def _post_fall(self, now: float) -> list[DetectedEvent]:
        f = self.fall_open
        if not f or f["escalated"] or f["ok"]:
            return []
        # recovery = sustained movement after the impact has settled, with an upright/moving activity
        recent = [e for tt, e in self.motion_series if tt >= max(now - 3.0, f["t"] + 3.0)]
        if len(recent) >= 4 and min(recent) > 0.06 and self.tracker.label in ("walking", "running", "upstairs", "downstairs"):
            self.fall_open = None  # wearer got up and is moving again
            return []
        if self.tracker.label == "standing" and now - f["t"] > 3.0:
            f.setdefault("upright_since", now)
            if now - f["upright_since"] >= 5.0:
                self.fall_open = None  # wearer got up
                return []
        else:
            f.pop("upright_since", None)
        if now - f["t"] >= NO_RECOVERY_S:
            f["escalated"] = True
            return [DetectedEvent("imu", "fall_no_recovery", 0.9, data={
                "seconds": round(now - f["t"]), "posture": self.posture, "fall_event_id": f.get("event_id")})]
        return []

    def _tamper(self, t: np.ndarray) -> list[DetectedEvent]:
        """A camera node should not move: detect being picked up, turned or knocked."""
        j = self.n
        w = int(1.0 * TARGET_HZ)
        if j < w:
            return []
        svm = np.linalg.norm(self.acc[j - w:j], axis=1)
        gyr = np.linalg.norm(self.gyr[j - w:j], axis=1)
        if (float(np.std(svm)) > 0.12 or float(np.mean(gyr)) > 0.6) and t[-1] - self.last_moved_t > 30:
            self.last_moved_t = float(t[-1])
            return [DetectedEvent("anomaly", "camera_moved", 0.8, data={
                "acc_std_g": round(float(np.std(svm)), 3), "gyro_mean_rad_s": round(float(np.mean(gyr)), 2)})]
        return []

    # ---------- outputs ----------
    def fall_acknowledged(self, ok: bool = True) -> dict | None:
        f = self.fall_open
        if f:
            f["ok"] = ok
        return f

    def snapshot(self) -> ImuSnapshot:
        if self.n:
            a = float(np.linalg.norm(self.acc[self.n - 1])) * G
            w = float(np.linalg.norm(self.gyr[self.n - 1])) / DEG2RAD
        else:
            a = w = 0.0
        label, conf = self.tracker.label, 0.0
        if self.n >= WINDOW:
            conf = float(self.tracker.p[LABELS.index(label)])
        r = self.last_raw_msg
        raw = {k: round(float(r[k]), 3) for k in ("ax", "ay", "az", "gx", "gy", "gz") if r.get(k) is not None}
        return ImuSnapshot(label if self.n >= WINDOW else "unknown", round(conf, 3), self.tracker.probs(), self.posture,
                           self.steps, self.cadence(), round(a, 2), round(w, 1), raw,
                           self.model.name if self.model is not None else "heuristic")

    def export(self, start_t: float, end_t: float) -> dict[str, np.ndarray] | None:
        """Canonical 50 Hz signal between two epoch times, for labelled datasets."""
        if not self.n:
            return None
        ts = self.t[:self.n]
        i, j = int(np.searchsorted(ts, start_t)), int(np.searchsorted(ts, end_t, side="right"))
        if j - i < 10:
            return None
        return {"t": ts[i:j].copy(), "acc_g": self.acc[i:j].copy(), "gyro_rad_s": self.gyr[i:j].copy(), "hz": np.array(TARGET_HZ)}

    def motion_energy(self, since: float) -> list[tuple[float, float]]:
        return [(t, e) for t, e in self.motion_series if t >= since]

    @property
    def last_t(self) -> float | None:
        return float(self.t[self.n - 1]) if self.n else None


__all__ = ["WearableAnalyzer", "ImuSnapshot", "CHANNELS", "WINDOW"]
