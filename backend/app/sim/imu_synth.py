"""Physically-plausible synthetic IMU streams for the simulator, tests and pipeline smoke tests.

Not a replacement for real datasets: the signals reproduce the features the detectors rely on
(gravity direction per posture, step cadence and impact amplitudes, free fall + impact + posture
change for falls) with random device orientation, noise and timestamp jitter, so the whole
stack can be exercised end to end without hardware.

Units match the phone protocol: acceleration incl. gravity in m/s^2, rotation rate in deg/s.
"""
from __future__ import annotations

import math

import numpy as np

G = 9.80665

ACTIVITIES = ["standing", "sitting", "lying", "walking", "running", "upstairs", "downstairs", "jumping",
              "fall", "sit_down_hard", "phone_drop"]


def _rot(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class ImuSynth:
    """Body frame: x forward, y left, z up. The device sits in a pocket with a random mounting."""

    def __init__(self, seed: int = 0, hz: float = 60.0, jitter_ms: float = 3.0, mount: np.ndarray | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.hz, self.jitter = hz, jitter_ms / 1000.0
        if mount is None:
            # phone upright in a trouser pocket (device y ~ up) with some random tilt/yaw
            mount = _rot("x", -90) @ _rot("z", self.rng.uniform(-180, 180)) @ _rot("x", self.rng.uniform(-15, 15))
        self.mount = mount  # body -> device rotation
        self.t = 0.0
        self.tilt = np.eye(3)  # current body posture rotation (thigh orientation)

    def _emit(self, acc_body_g: np.ndarray, gyro_body: np.ndarray, posture: np.ndarray) -> list[dict]:
        n = len(acc_body_g)
        out = []
        R = self.mount
        for k in range(n):
            P = posture[k] if posture.ndim == 3 else posture
            grav = P.T @ np.array([0, 0, 1.0])  # gravity expressed in thigh frame
            a = R @ (grav + acc_body_g[k]) + self.rng.normal(0, 0.012, 3)
            w = R @ gyro_body[k] + self.rng.normal(0, 0.015, 3)
            ts = self.t + self.rng.uniform(-self.jitter, self.jitter)
            self.t += 1.0 / self.hz
            out.append({"t": int(ts * 1000), "ax": float(a[0] * G), "ay": float(a[1] * G), "az": float(a[2] * G),
                        "gx": float(math.degrees(w[0])), "gy": float(math.degrees(w[1])), "gz": float(math.degrees(w[2]))})
        return out

    def generate(self, activity: str, seconds: float) -> list[dict]:
        n = int(seconds * self.hz)
        tt = np.arange(n) / self.hz
        acc = np.zeros((n, 3))
        gyr = np.zeros((n, 3))
        rng = self.rng
        upright, seated, lying = np.eye(3), _rot("y", 85), _rot("x", 90)
        if activity == "standing":
            acc += rng.normal(0, 0.008, (n, 3))
            self.tilt = upright
            return self._emit(acc, gyr, upright)
        if activity == "sitting":
            acc += rng.normal(0, 0.006, (n, 3))
            self.tilt = seated
            return self._emit(acc, gyr, seated)
        if activity == "lying":
            acc += rng.normal(0, 0.004, (n, 3))
            self.tilt = lying
            return self._emit(acc, gyr, lying)
        if activity in ("walking", "upstairs", "downstairs", "running"):
            f = {"walking": 1.9, "upstairs": 1.6, "downstairs": 2.0, "running": 2.8}[activity] * rng.uniform(0.93, 1.07)
            amp = {"walking": 0.28, "upstairs": 0.33, "downstairs": 0.38, "running": 0.95}[activity]
            ph = 2 * math.pi * f * tt
            if activity == "running":
                vert = amp * (np.maximum(0, np.sin(ph)) ** 2 * 2.2 - 0.55)
            else:
                vert = amp * np.sin(ph) + 0.08 * np.sin(2 * ph)
            acc[:, 2] = vert
            acc[:, 0] = 0.4 * amp * np.sin(ph / 2 + 0.6)
            acc[:, 1] = 0.15 * amp * np.sin(ph / 2)
            gyr[:, 1] = (2.2 if activity == "running" else 0.9) * np.sin(ph / 2)  # thigh swing (pitch)
            gyr[:, 2] = 0.2 * np.sin(ph / 2 + 1.0)
            acc += rng.normal(0, 0.03, (n, 3))
            # thigh swing changes the gravity projection a little
            post = np.stack([_rot("y", 20 * math.sin(p / 2)) for p in ph])
            self.tilt = upright
            return self._emit(acc, gyr, post)
        if activity == "jumping":
            period = 1.0
            post = upright
            for k, tk in enumerate(tt):
                ph = (tk % period) / period
                if ph < 0.15:
                    acc[k, 2] = 1.2  # push-off
                elif ph < 0.5:
                    acc[k, 2] = -0.92  # airborne
                elif ph < 0.56:
                    acc[k, 2] = 2.6 * math.exp(-(ph - 0.5) * 40)  # landing
                else:
                    acc[k, 2] = 0.05 * math.sin(ph * 20)
            acc += rng.normal(0, 0.03, (n, 3))
            self.tilt = upright
            return self._emit(acc, gyr, post)
        if activity in ("fall", "sit_down_hard", "phone_drop"):
            return self._transition(activity, rng)
        raise ValueError(f"unknown activity {activity}")

    def _transition(self, kind: str, rng: np.random.Generator) -> list[dict]:
        out = []
        hz = self.hz
        if kind == "fall":
            out += self.generate("walking", 2.0)
            # 0.4 s fall: near free fall while rotating to horizontal, then impact, then lying still
            n_ff = int(0.4 * hz)
            n_imp = int(0.12 * hz)
            post = np.stack([_rot("x", 90 * min(1, k / n_ff)) for k in range(n_ff)])
            acc = np.zeros((n_ff, 3))
            acc[:, 2] = -0.8 + rng.normal(0, 0.03, n_ff)
            gyr = np.zeros((n_ff, 3))
            gyr[:, 0] = math.radians(90) / 0.4
            out += self._emit(acc, gyr, post)
            acc = np.zeros((n_imp, 3))
            peak = rng.uniform(3.5, 6.0)
            acc[:, 1] = peak * np.exp(-np.arange(n_imp) / (0.03 * hz))
            out += self._emit(acc, np.zeros((n_imp, 3)), _rot("x", 90))
            self.tilt = _rot("x", 90)
            out += self.generate("lying", 4.0)
        elif kind == "sit_down_hard":
            out += self.generate("standing", 2.0)
            n_tr = int(0.6 * hz)
            post = np.stack([_rot("y", 85 * k / n_tr) for k in range(n_tr)])
            acc = np.zeros((n_tr, 3))
            acc[: n_tr // 2, 2] = -0.25
            acc[n_tr // 2: n_tr // 2 + 4, 2] = 1.0  # contact with the chair, ~2 g total
            gyr = np.zeros((n_tr, 3))
            gyr[:, 1] = math.radians(85) / 0.6
            out += self._emit(acc, gyr, post)
            out += self.generate("sitting", 4.0)
        else:  # phone_drop: the phone alone falls on a table and lies flat (no wearer fall)
            out += self.generate("standing", 2.0)
            n_ff = int(0.3 * hz)
            acc = np.zeros((n_ff, 3))
            acc[:, 2] = -0.97
            out += self._emit(acc, np.zeros((n_ff, 3)), np.eye(3))
            n_imp = int(0.06 * hz)
            acc = np.zeros((n_imp, 3))
            acc[:, 2] = 6.0 * np.exp(-np.arange(n_imp) / 2)
            out += self._emit(acc, np.zeros((n_imp, 3)), np.eye(3))
            out += self._emit(np.zeros((int(4 * hz), 3)), np.zeros((int(4 * hz), 3)), np.eye(3))
        return out


def gps_track(lat0: float, lon0: float, waypoints_m: list[tuple[float, float]], speed: float, hz: float = 1.0,
              noise_m: float = 4.0, seed: int = 0, t0: float = 0.0) -> list[dict]:
    """Walk along waypoints (metres east, north of lat0/lon0) at a speed, with GPS noise."""
    rng = np.random.default_rng(seed)
    kx = math.radians(1) * 6_371_008.8 * math.cos(math.radians(lat0))
    ky = math.radians(1) * 6_371_008.8
    fixes, t = [], t0
    for (x1, y1), (x2, y2) in zip(waypoints_m, waypoints_m[1:]):
        dist = math.hypot(x2 - x1, y2 - y1)
        steps = max(1, int(dist / max(speed, 1e-3) * hz)) if speed > 0 else int(hz * 10)
        for k in range(steps):
            f = k / steps
            x, y = x1 + (x2 - x1) * f + rng.normal(0, noise_m * 0.7), y1 + (y2 - y1) * f + rng.normal(0, noise_m * 0.7)
            fixes.append({"lat": lat0 + y / ky, "lon": lon0 + x / kx, "accuracy": noise_m * rng.uniform(1.0, 2.0),
                          "speed": speed, "t": int(t * 1000)})
            t += 1.0 / hz
    return fixes
