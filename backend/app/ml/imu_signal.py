"""IMU signal processing shared by the live server and the training scripts (numpy only).

Canonical representation used everywhere (dataset loaders, live phones, ESP32):
  * sample rate  : TARGET_HZ (50 Hz), resampled by linear interpolation onto a uniform grid
  * accelerometer: acceleration INCLUDING gravity, in units of g, device axes
  * gyroscope    : angular rate in rad/s, device axes (zeros when the device has no gyro)
  * window       : WINDOW samples (2.56 s, the UCI-HAR convention), CHANNELS features per sample

Model input is float32 [batch, CHANNELS, WINDOW] with channels
  ax, ay, az, gx, gy, gz, |a|, |g|
"""
from __future__ import annotations

import numpy as np

G = 9.80665
TARGET_HZ = 50.0
WINDOW = 128
CHANNELS = 8
LABELS = ["standing", "sitting", "lying", "walking", "running", "upstairs", "downstairs", "jumping", "fall",
          # added for the trained model (public datasets: PAMAP2, KU-HAR, UP-Fall); the heuristic never outputs them
          "cycling", "picking_up", "getting_up"]
STATIC = {"standing", "sitting", "lying"}


def resample(t: np.ndarray, x: np.ndarray, hz: float = TARGET_HZ, t0: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Linear-interpolate irregular samples x[N, C] at times t[N] (s) onto a uniform grid."""
    if len(t) < 2:
        return t.copy(), x.copy()
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    t, x = t[keep], x[keep]
    start = t[0] if t0 is None else t0
    grid = np.arange(start, t[-1] + 1e-9, 1.0 / hz)
    out = np.empty((len(grid), x.shape[1]), np.float32)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(grid, t, x[:, c])
    return grid, out


def make_features(acc_g: np.ndarray, gyro_rad: np.ndarray) -> np.ndarray:
    """[N,3] acc (g) + [N,3] gyro (rad/s) -> [CHANNELS, N] float32."""
    a = np.asarray(acc_g, np.float32)
    g = np.asarray(gyro_rad, np.float32)
    feats = np.concatenate([a, g, np.linalg.norm(a, axis=1, keepdims=True), np.linalg.norm(g, axis=1, keepdims=True)], axis=1)
    return np.ascontiguousarray(feats.T, dtype=np.float32)


def sliding_windows(x: np.ndarray, size: int = WINDOW, step: int = WINDOW // 2) -> np.ndarray:
    """x[C, N] -> [K, C, size]"""
    n = x.shape[1]
    if n < size:
        return np.empty((0, x.shape[0], size), np.float32)
    idx = np.arange(0, n - size + 1, step)
    return np.stack([x[:, i:i + size] for i in idx]).astype(np.float32)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniform random 3-D rotation matrix (orientation-invariance augmentation)."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], np.float32)


def gravity_vector(acc_g: np.ndarray) -> np.ndarray:
    """Mean acceleration (approx. gravity in device axes) of a quiet stretch, unit length."""
    v = np.asarray(acc_g, np.float64).mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    c = float(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def dominant_freq(x: np.ndarray, hz: float = TARGET_HZ, fmin: float = 0.6, fmax: float = 5.0) -> tuple[float, float]:
    """Dominant frequency (Hz) of a 1-D signal in [fmin, fmax] and its share of band power."""
    x = np.asarray(x, np.float64) - np.mean(x)
    if len(x) < 16 or np.allclose(x, 0):
        return 0.0, 0.0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / hz)
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any() or spec[band].sum() <= 0:
        return 0.0, 0.0
    i = np.argmax(spec[band])
    return float(freqs[band][i]), float(spec[band][i] / (spec[1:].sum() + 1e-12))
