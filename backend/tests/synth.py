"""Synthetic COCO-17 skeleton windows for tests (pixels, ~10 fps, 2 s)."""
import numpy as np

BASE = {  # standing person, hips at (200, 300), torso 100 px
    0: (200, 160), 1: (195, 155), 2: (205, 155), 3: (190, 160), 4: (210, 160),
    5: (180, 200), 6: (220, 200), 7: (170, 250), 8: (230, 250), 9: (168, 295), 10: (232, 295),
    11: (188, 300), 12: (212, 300), 13: (188, 400), 14: (212, 400), 15: (188, 500), 16: (212, 500),
}


def person(kind: str, phase: float, rng, dx: float = 0.0) -> np.ndarray:
    kp = np.array([[*BASE[i], 1.0] for i in range(17)], dtype=np.float32)
    if kind == "sitting":  # thighs horizontal, shins vertical: ankle-hip vertical gap similar to standing torso
        kp[13] = (150, 305, 1); kp[14] = (250, 305, 1)
        kp[15] = (150, 400, 1); kp[16] = (250, 400, 1)
    elif kind == "punching":
        ext = 70 * max(0.0, np.sin(phase * 2 * np.pi * 2.5))
        kp[9, :2] = (168 - ext, 220); kp[10, :2] = (232 + ext * 0.5, 220)
        kp[7, :2] = (175 - ext * 0.5, 215)
    elif kind == "walking":
        s = 25 * np.sin(phase * 2 * np.pi * 1.5)
        kp[15, 0] += s; kp[16, 0] -= s; kp[13, 0] += s / 2; kp[14, 0] -= s / 2
        kp[:, 0] += phase * 120
    kp[:, 0] += dx
    kp[:, :2] += rng.normal(0, 3, (17, 2))
    return kp


def bbox_of(kp: np.ndarray) -> np.ndarray:
    return np.array([kp[:, 0].min() - 10, kp[:, 1].min() - 20, kp[:, 0].max() + 10, kp[:, 1].max() + 10], np.float32)


def action_window(kind: str, rng, n: int = 20) -> dict:
    t = np.linspace(0, 2.0, n) + 1000 + rng.uniform(0, 100)
    kps = [person(kind, (ti - t[0]) / 2.0, rng)[None] for ti in t]
    return {"t": t, "kp": np.stack(kps), "bbox": np.stack([bbox_of(k[0])[None] for k in kps])}


def pair_window(kind: str, rng, n: int = 20) -> dict:
    t = np.linspace(0, 2.0, n) + 1000
    frames_kp, frames_bb = [], []
    for ti in t:
        ph = (ti - t[0]) / 2.0
        if kind == "fighting":
            a, b = person("punching", ph, rng), person("punching", ph + 0.3, rng, dx=110)
        elif kind == "talking":
            a, b = person("standing", ph, rng), person("standing", ph, rng, dx=140)
        else:  # no_interaction: far apart
            a, b = person("walking", ph, rng), person("standing", ph, rng, dx=600)
        frames_kp.append(np.stack([a, b]))
        frames_bb.append(np.stack([bbox_of(a), bbox_of(b)]))
    return {"t": t, "kp": np.stack(frames_kp), "bbox": np.stack(frames_bb)}
