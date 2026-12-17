"""Keypoint windows: the unit of data for action and interaction learning.

A window covers the last WINDOW_SECONDS of one track (task "action", P=1) or of two tracks
(task "interaction", P=2) and is a dict of numpy arrays:

  t    (N,)           timestamps in seconds (any frame rate; frames are resampled to T_STEPS)
  kp   (N, P, 17, 3)  COCO-17 keypoints in pixels + visibility (YOLO-pose order)
  bbox (N, P, 4)      x1, y1, x2, y2 in pixels

Windows are stored raw (.npz) so the features and models can change without re-collecting data.
Two feature views are derived here:
  * stgcn_input()  -> (C=5, T, V, M) tensor for the ST-GCN (x, y, visibility, dx, dy)
  * handcrafted()  -> flat vector for the gradient-boosting model (pose stats, joint speeds, geometry,
                      and for pairs the distances / closing speed / limb-to-body contacts between people)
Coordinates are centred on the people's hips and scaled by torso length, so they do not depend on
camera distance or image size.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

WINDOW_SECONDS = 2.0
T_STEPS = 32
MIN_VIS = 0.3
VIS_ON = 0.95  # value of the visibility channel for every joint seen (NTU 'tracked')
V = 17
FLIP_INDEX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 9, 10, 11, 12, 15, 16


def make_window(frames: list[tuple[float, np.ndarray, np.ndarray]]) -> dict:
    """frames: [(t, kp (P,17,3), bbox (P,4)), ...] in time order."""
    return {
        "t": np.asarray([f[0] for f in frames], dtype=np.float64),
        "kp": np.stack([np.asarray(f[1], dtype=np.float32).reshape(-1, V, 3) for f in frames]),
        "bbox": np.stack([np.asarray(f[2], dtype=np.float32).reshape(-1, 4) for f in frames]),
    }


def save_window(path: Path, w: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=w["t"], kp=w["kp"], bbox=w["bbox"])


def load_window(path: Path | str) -> dict:
    with np.load(path) as z:
        return {"t": z["t"], "kp": z["kp"], "bbox": z["bbox"]}


def mirror(w: dict) -> dict:
    """Left-right mirrored copy (x -> -x, left/right joints swapped). Every action and interaction label is
    symmetric, so this doubles the training data and gives test-time augmentation for free."""
    kp = w["kp"][:, :, FLIP_INDEX].copy()
    kp[..., 0] *= -1
    bb = w["bbox"].copy()
    bb[..., 0], bb[..., 2] = -w["bbox"][..., 2], -w["bbox"][..., 0]
    return {"t": w["t"], "kp": kp, "bbox": bb}


def num_persons(w: dict) -> int:
    return int(w["kp"].shape[1])


def duration(w: dict) -> float:
    return float(w["t"][-1] - w["t"][0]) if len(w["t"]) else 0.0


def _order_persons(kp: np.ndarray, bbox: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Put the left-most person first so pair features do not depend on track ids."""
    if kp.shape[1] < 2:
        return kp, bbox
    cx = ((bbox[..., 0] + bbox[..., 2]) / 2).mean(axis=0)
    order = np.argsort(cx)
    return kp[:, order], bbox[:, order]


def resample(w: dict, steps: int = T_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """Resample onto a fixed WINDOW_SECONDS time grid ending at the last frame.

    Frame-rate independent: 2 fps and 30 fps windows map to the same time axis, so speeds keep their meaning.
    Positions are linearly interpolated between the two nearest frames (where the keypoint is visible in both).
    Nearest-frame resampling turned a 5 fps live stream into a staircase (each pose repeated ~6 times, then a
    jump) that looks nothing like the smooth 30 fps training windows, and the action model misread it.
    Time before the first frame repeats the first frame.
    """
    t = w["t"]
    kp, bbox = _order_persons(w["kp"], w["bbox"])
    kp, bbox = kp.astype(np.float32), bbox.astype(np.float32)
    if len(t) == 1:
        idx = np.zeros(steps, dtype=int)
        return kp[idx], bbox[idx]
    targets = t[-1] - WINDOW_SECONDS + np.linspace(0.0, WINDOW_SECONDS, steps)
    hi = np.clip(np.searchsorted(t, targets), 1, len(t) - 1)
    lo = hi - 1
    span = np.maximum(t[hi] - t[lo], 1e-6)
    a = np.clip((targets - t[lo]) / span, 0.0, 1.0).astype(np.float32)  # 0 = lo frame, 1 = hi frame
    near = np.where(a <= 0.5, lo, hi)
    out_kp = kp[near].copy()
    both = (kp[lo][..., 2] > 0) & (kp[hi][..., 2] > 0)  # (steps, P, V)
    a_kp = a[:, None, None, None]
    lerp = kp[lo] * (1 - a_kp) + kp[hi] * a_kp
    out_kp[..., :2] = np.where(both[..., None], lerp[..., :2], out_kp[..., :2])
    a_bb = a[:, None, None]
    out_bb = bbox[lo] * (1 - a_bb) + bbox[hi] * a_bb
    return out_kp.astype(np.float32), out_bb.astype(np.float32)


def _nanmid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([a, b]), axis=0)


def normalize(kp: np.ndarray, bbox: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """kp (T,P,17,3) pixels -> xy (T,P,17,2) in torso units around the hips (NaN = not visible), vis, scale."""
    vis = kp[..., 2]
    xy = kp[..., :2].copy()
    xy[vis < MIN_VIS] = np.nan
    hip = _nanmid(xy[:, :, L_HIP], xy[:, :, R_HIP])  # (T,P,2)
    sh = _nanmid(xy[:, :, L_SH], xy[:, :, R_SH])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        torso = np.linalg.norm(sh - hip, axis=-1)
        scale = float(np.nanmedian(torso)) if np.isfinite(torso).any() else np.nan
        if not np.isfinite(scale) or scale < 1:
            scale = float(np.median(bbox[..., 3] - bbox[..., 1])) / 3.0
        scale = max(scale, 1.0)
        center = np.nanmean(hip.reshape(-1, 2), axis=0)
    if not np.isfinite(center).all():
        center = np.array([(bbox[..., 0] + bbox[..., 2]).mean() / 2, (bbox[..., 1] + bbox[..., 3]).mean() / 2])
    return (xy - center) / scale, vis, scale


def stgcn_input(w: dict, steps: int = T_STEPS) -> np.ndarray:
    """(C=5, T, V, M=P) float32: x, y, visibility, dx/dt, dy/dt (missing joints are 0)."""
    kp, bbox = resample(w, steps)
    xy, vis, _ = normalize(kp, bbox)
    ok = np.isfinite(xy).all(-1)
    xy0 = np.where(ok[..., None], xy, 0.0)
    dt = WINDOW_SECONDS / (steps - 1)
    vel = np.zeros_like(xy0)
    vel[1:] = (xy0[1:] - xy0[:-1]) / dt
    both = np.zeros_like(ok)
    both[1:] = ok[1:] & ok[:-1]
    vel[~both] = 0.0
    # Visibility is a presence flag, not the detector's confidence. NTU's Kinect skeletons (most of the training
    # data) carry 0.95 for tracked and 0.5 for inferred joints, and inferred joints are common when people lie
    # or fall. YOLO reports 0.5-0.8 for ordinary visible limbs, so live upright people looked "inferred" and the
    # model said lying/falling on 87% of frames (2026-12-17 live test). Same value for every visible joint.
    x = np.concatenate([xy0, (ok * VIS_ON)[..., None].astype(np.float32), vel / 5.0], axis=-1)  # (T,P,V,5)
    return np.ascontiguousarray(x.transpose(3, 0, 2, 1), dtype=np.float32)  # (5,T,V,P)


def _person_features(xy: np.ndarray, vis: np.ndarray, bbox: np.ndarray, dt: float) -> list[np.ndarray]:
    """xy (T,17,2) normalized, vis (T,17), bbox (T,4) pixels."""
    f = []
    f += [np.nanmean(xy, 0).ravel(), np.nanstd(xy, 0).ravel(), xy[-1].ravel(), vis.mean(0)]
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=-1) / dt  # (T-1,17) torso lengths / s
    f += [np.nanmean(speed, 0), np.nanmax(np.where(np.isfinite(speed), speed, -np.inf), 0)]
    hip = _nanmid(xy[:, L_HIP], xy[:, R_HIP])
    sh = _nanmid(xy[:, L_SH], xy[:, R_SH])
    hip_ok = hip[np.isfinite(hip).all(-1)]
    disp = hip_ok[-1] - hip_ok[0] if len(hip_ok) >= 2 else np.array([np.nan, np.nan])
    hip_speed = np.linalg.norm(np.diff(hip, axis=0), axis=-1) / dt
    tv = sh - hip
    torso_angle = np.degrees(np.arctan2(np.abs(tv[:, 0]), np.abs(tv[:, 1]) + 1e-6))
    bw, bh = bbox[:, 2] - bbox[:, 0], np.maximum(bbox[:, 3] - bbox[:, 1], 1.0)
    bc = np.stack([(bbox[:, 0] + bbox[:, 2]) / 2, (bbox[:, 1] + bbox[:, 3]) / 2], -1)
    box_speed = np.linalg.norm(np.diff(bc, axis=0), axis=-1) / bh[1:] / dt
    knee_hip = _nanmid(xy[:, 13], xy[:, 14])[:, 1] - hip[:, 1]  # small when sitting (thighs horizontal)
    ank_hip = _nanmid(xy[:, L_ANK], xy[:, R_ANK])[:, 1] - hip[:, 1]
    f.append(np.array([
        disp[0], disp[1], np.nanmax(hip_speed) if np.isfinite(hip_speed).any() else np.nan,
        np.nanmean(torso_angle), torso_angle[-1],
        (bw / bh).mean(), bw[-1] / bh[-1], bh[-1] / bh[0], box_speed.max() if len(box_speed) else 0.0,
        np.nanmean(knee_hip), np.nanmean(ank_hip),
    ]))
    return f


def _min_dist(points: np.ndarray, target: np.ndarray) -> float:
    """Min over time of the distance between any of `points` (T,k,2) and `target` (T,2)."""
    d = np.linalg.norm(points - target[:, None], axis=-1)
    return float(np.nanmin(d)) if np.isfinite(d).any() else np.nan


def handcrafted(w: dict, steps: int = T_STEPS) -> np.ndarray:
    kp, bbox = resample(w, steps)
    xy, vis, scale = normalize(kp, bbox)
    dt = WINDOW_SECONDS / (steps - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        feats: list[np.ndarray] = []
        for p in range(xy.shape[1]):
            feats += _person_features(xy[:, p], vis[:, p], bbox[:, p], dt)
        if xy.shape[1] >= 2:
            a, b = xy[:, 0], xy[:, 1]
            ha, hb = _nanmid(a[:, L_HIP], a[:, R_HIP]), _nanmid(b[:, L_HIP], b[:, R_HIP])
            ta, tb = _nanmid(ha, _nanmid(a[:, L_SH], a[:, R_SH])), _nanmid(hb, _nanmid(b[:, L_SH], b[:, R_SH]))
            dist = np.linalg.norm(ha - hb, axis=-1)
            closing = -np.diff(dist) / dt
            x1 = np.maximum(bbox[:, 0, 0], bbox[:, 1, 0]); y1 = np.maximum(bbox[:, 0, 1], bbox[:, 1, 1])
            x2 = np.minimum(bbox[:, 0, 2], bbox[:, 1, 2]); y2 = np.minimum(bbox[:, 0, 3], bbox[:, 1, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            area = (bbox[:, :, 2] - bbox[:, :, 0]) * (bbox[:, :, 3] - bbox[:, :, 1])
            iou = inter / np.maximum(area.sum(1) - inter, 1.0)
            fin = dist[np.isfinite(dist)]
            feats.append(np.array([
                np.nanmean(dist), np.nanmin(dist) if len(fin) else np.nan, fin[-1] if len(fin) else np.nan,
                fin[-1] - fin[0] if len(fin) >= 2 else np.nan,
                np.nanmax(closing) if np.isfinite(closing).any() else np.nan,
                _min_dist(a[:, [L_WR, R_WR]], tb), _min_dist(b[:, [L_WR, R_WR]], ta),
                _min_dist(a[:, [L_ANK, R_ANK]], tb), _min_dist(b[:, [L_ANK, R_ANK]], ta),
                iou.max(), iou.mean(),
            ]))
    return np.concatenate([np.asarray(x, dtype=np.float32).ravel() for x in feats])
