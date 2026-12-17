"""CHAD (Charlotte Anomaly Dataset) -> action training windows from real CCTV.

CHAD: 412 videos from 4 parking-lot CCTV cameras (https://github.com/TeCSAR-UNCC/CHAD). CHAD_Meta has, per video,
annotations/<name>.pkl = {frame: {person_id: [bbox xywh, keypoints (17, 3) x y conf]}} and
anomaly_labels/<name>.npy = 0/1 per frame, plus splits/train_split_2.txt / test_split_2.txt (60/40 with anomalies
in both). Only the videos' names are needed; the video files themselves are not read.

Why: every clip the action model learned from before 2026-12-17 was either Kinect/lab footage or a fall, so on
real camera video it called almost everyone "falling". CHAD gives thousands of people simply walking, standing
and loitering, seen by real CCTV cameras, which is what the model must learn to leave alone.

CHAD marks only *when* something anomalous happens, not what, so anomalous frames are skipped. Normal windows get
a label from the geometry rules when the rules say the same thing for nearly the whole window (walking, standing,
running, sitting), and "other" otherwise. Falls, fights etc. keep coming from NTU / HMDB51 / Le2i.

  python -m training.actions.build_cache --dataset chad --root D:\\SecuritySurveillance\\datasets\\CHAD_Meta
"""
from __future__ import annotations

import logging
import pickle
import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from app.ml.actions import ActionRecognizer, full_body
from app.ml.learning.windows import WINDOW_SECONDS, make_window, stgcn_input
from app.ml.types import Detection

log = logging.getLogger(__name__)
FPS = 30.0
RULE_LABELS = {"walking", "standing", "running", "sitting"}
AGREE = 0.9  # share of a window's frames the rules must agree on before the window takes that label


def _split_names(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for sp in ("train", "test"):
        f = root / "splits" / f"{sp}_split_2.txt"
        if f.exists():
            for line in f.read_text().split():
                out[Path(line.strip()).stem] = sp
    return out


def _tracks(ann: dict) -> dict:
    """{person_id: [(frame, bbox xyxy, kp (17, 3))]} sorted by frame."""
    tracks: dict = {}
    for frame, people in ann.items():
        try:
            f = int(frame)
        except (TypeError, ValueError):
            continue
        for pid, val in (people or {}).items():
            try:
                box, kp = np.asarray(val[0], np.float32).reshape(-1)[:4], np.asarray(val[1], np.float32).reshape(-1, 3)
            except (IndexError, ValueError, TypeError):
                continue
            if kp.shape != (17, 3):
                continue
            x, y, w, h = box
            tracks.setdefault(pid, []).append((f, np.array([x, y, x + w, y + h], np.float32), kp))
    for v in tracks.values():
        v.sort(key=lambda r: r[0])
    return tracks


def _runs(rows: list, gap: int = 2) -> list[list]:
    """Split a track where frames are missing (more than `gap` frames)."""
    out, cur = [], []
    for r in rows:
        if cur and r[0] - cur[-1][0] > gap:
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def video_windows(ann: dict, anomaly: np.ndarray | None, *, fps: float = FPS, stride_s: float = 2.0,
                  max_windows: int = 40, rng: np.random.Generator | None = None) -> list[tuple[dict, str]]:
    """(window, label) for normal-only windows of one video, at most `max_windows` of them."""
    win = int(round(WINDOW_SECONDS * fps))
    stride = max(1, int(round(stride_s * fps)))
    out: list[tuple[dict, str]] = []
    for pid, rows in _tracks(ann).items():
        for run in _runs(rows):
            if len(run) < win:
                continue
            rules = ActionRecognizer()  # rule label per frame of this run
            labels = []
            for f, box, kp in run:
                d = Detection(1, tuple(map(float, box)), 1.0, kp)
                rules([d], f / fps)
                labels.append(d.action if full_body(kp) else None)
            for s in range(0, len(run) - win + 1, stride):
                seg = run[s:s + win]
                frames = [r[0] for r in seg]
                if anomaly is not None and anomaly[min(frames):max(frames) + 1].any():
                    continue  # something anomalous happens around here, and CHAD doesn't say what
                if np.mean([full_body(r[2]) for r in seg]) < 0.8:
                    continue  # mostly occluded or cut off
                lab = Counter(l for l in labels[s:s + win] if l is not None).most_common(1)
                label = "other"
                if lab and lab[0][0] in RULE_LABELS and lab[0][1] >= AGREE * win:
                    label = lab[0][0]
                w = make_window([(r[0] / fps, r[2][None], r[1][None]) for r in seg])
                out.append((w, label))
    if len(out) > max_windows:
        rng = rng or np.random.default_rng(0)
        keep = rng.choice(len(out), max_windows, replace=False)
        out = [out[i] for i in sorted(keep)]
    return out


def build_cache(root: Path, cache_dir: Path, *, max_per_video: int = 40, fps: float = FPS, seed: int = 0) -> Path | None:
    root = Path(root)
    ann_dir = root / "annotations" if (root / "annotations").exists() else root
    lab_dir = root / "anomaly_labels"
    splits = _split_names(root)
    rng = np.random.default_rng(seed)
    X, y, split, group, clip = [], [], [], [], []
    files = sorted(ann_dir.glob("*.pkl")) + sorted(ann_dir.glob("*.pickle"))
    for i, f in enumerate(files):
        name = f.stem
        with open(f, "rb") as fh:
            ann = pickle.load(fh)
        npy = lab_dir / f"{name}.npy"
        anomaly = np.load(npy).astype(bool) if npy.exists() else None
        if anomaly is None and name.endswith("_1"):
            continue  # has anomalies but no frame labels: can't tell normal frames apart
        m = re.match(r"(\d+)_(\d+)", name)
        grp = f"chad:{m.group(2) if m else name}"  # the same moment seen by 4 cameras stays on one side
        sp = splits.get(name, "test" if zlib.crc32(grp.encode()) % 5 == 0 else "train")
        for w, label in video_windows(ann, anomaly, fps=fps, max_windows=max_per_video, rng=rng):
            X.append(stgcn_input(w).astype(np.float16))
            y.append(label), split.append(sp), group.append(grp), clip.append(name)
        if (i + 1) % 25 == 0:
            log.info("CHAD %d/%d videos, %d windows", i + 1, len(files), len(X))
    if not X:
        log.warning("CHAD: no windows found under %s", root)
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / "chad_action.npz"
    np.savez(out, X=np.stack(X), label=np.array(y), split=np.array(split), group=np.array(group), clip=np.array(clip))
    counts = Counter(zip(y, split))
    log.info("CHAD action: %d windows -> %s", len(X), out)
    for lab in sorted(set(y)):
        log.info("  %-12s train %6d  test %6d", lab, counts[(lab, "train")], counts[(lab, "test")])
    return out
