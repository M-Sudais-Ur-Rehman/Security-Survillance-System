"""Segments -> fixed windows in the canonical format, plus training-time augmentation."""
from __future__ import annotations

import numpy as np

from app.ml.imu_signal import LABELS, TARGET_HZ, WINDOW, make_features, random_rotation, resample, sliding_windows

from .datasets import Segment


def segment_windows(seg: Segment, step: int = WINDOW // 2) -> tuple[np.ndarray, np.ndarray]:
    """Return windows [K, CHANNELS, WINDOW] and a gyro-present flag per window."""
    n = len(seg.acc_g)
    t = np.arange(n) / seg.hz
    gyro = seg.gyro_rad if seg.gyro_rad is not None else np.zeros((n, 3))
    _, x = resample(t, np.concatenate([seg.acc_g, gyro], 1), TARGET_HZ)
    feats = make_features(x[:, :3], x[:, 3:])
    if seg.label == "fall":
        if seg.peak_index is None:
            return np.empty((0, feats.shape[0], WINDOW), np.float32), np.empty(0, bool)
        p = int(seg.peak_index * TARGET_HZ / seg.hz)
        # windows where the impact sits between 25 % and 75 % of the window (several shifted copies)
        starts = [p - off for off in range(WINDOW // 4, 3 * WINDOW // 4 + 1, 8)]
        wins = [feats[:, s:s + WINDOW] for s in starts if s >= 0 and s + WINDOW <= feats.shape[1]]
        w = np.stack(wins).astype(np.float32) if wins else np.empty((0, feats.shape[0], WINDOW), np.float32)
    else:
        w = sliding_windows(feats, WINDOW, step)
    return w, np.full(len(w), seg.gyro_rad is not None)


def build(segments: list[Segment]) -> dict[str, np.ndarray]:
    xs, ys, subj, src, has_g = [], [], [], [], []
    for seg in segments:
        w, g = segment_windows(seg)
        if not len(w):
            continue
        xs.append(w)
        ys.append(np.full(len(w), LABELS.index(seg.label)))
        subj += [seg.subject] * len(w)
        src += [seg.source] * len(w)
        has_g.append(g)
    return {"x": np.concatenate(xs), "y": np.concatenate(ys), "subject": np.array(subj), "source": np.array(src),
            "has_gyro": np.concatenate(has_g)}


def augment(x: np.ndarray, rng: np.random.Generator, gyro_dropout: float = 0.15) -> np.ndarray:
    """x [B, 8, T]: random 3-D rotation (device orientation), amplitude scaling, noise, gyro dropout."""
    out = x.copy()
    for i in range(len(out)):
        R = random_rotation(rng)
        out[i, 0:3] = R @ out[i, 0:3]
        out[i, 3:6] = R @ out[i, 3:6]
        s = rng.uniform(0.9, 1.1)
        out[i, 0:3] *= s
        out[i, 3:6] *= rng.uniform(0.9, 1.1)
        out[i, 0:6] += rng.normal(0, 0.01, (6, out.shape[2]))
        if rng.random() < gyro_dropout:
            out[i, 3:6] = 0
        shift = rng.integers(-8, 9)
        if shift:
            out[i] = np.roll(out[i], shift, axis=1)
    out[:, 6] = np.linalg.norm(out[:, 0:3], axis=1)
    out[:, 7] = np.linalg.norm(out[:, 3:6], axis=1)
    return out
