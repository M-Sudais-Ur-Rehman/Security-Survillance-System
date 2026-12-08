"""Public 2-D skeleton datasets -> cached ST-GCN inputs for the action / interaction models.

Reads the PYSKL / MMAction2 2-D skeleton pickles (HRNet COCO-17 keypoints, the same joint layout YOLO-pose
gives us, so no retargeting is needed):

  ntu60_2d.pkl  ntu120_2d.pkl  hmdb51_2d.pkl  ucf101_2d.pkl     one file each, keypoints inline
  k400_2d.pkl + kpfiles/*.pkl                                   Kinetics-400: table of contents + keypoint files

A pickle is {"split": {name: [frame_dir, ...]}, "annotations": [{frame_dir, label, total_frames, img_shape,
keypoint [M,T,17,2], keypoint_score [M,T,17]}, ...]}. Every clip becomes up to --windows-per-clip 2-second
windows in the live format (app/ml/learning/windows.py), so training sees exactly what the live system
sees, then the windows are turned into ST-GCN inputs and written to a cache folder as float16 arrays:

  <cache>/<dataset>_<task>.npz  X [N,5,32,17,P] float16, label, split (train/test), group, clip

The official subject-independent splits are kept (NTU cross-subject, HMDB/UCF split 1, K400 train/val), so
the test accuracy is measured on people / videos the model never saw.
"""
from __future__ import annotations

import logging
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np

from app.ml.learning.taxonomy import labels as taxonomy_labels
from app.ml.learning.windows import WINDOW_SECONDS, stgcn_input

from . import sources

log = logging.getLogger(__name__)
TEST_SPLITS = ("xsub_val", "test1", "val", "test")
TRAIN_SPLITS = ("xsub_train", "train1", "train")
DEFAULT_FPS = 30.0


def load_pickle(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def split_of(data: dict) -> dict[str, str]:
    """frame_dir -> "train" | "test" from the first matching official split pair."""
    splits = data.get("split", {})
    out: dict[str, str] = {}
    test_key = next((k for k in TEST_SPLITS if k in splits), None)
    train_key = next((k for k in TRAIN_SPLITS if k in splits), None)
    for k, name in ((train_key, "train"), (test_key, "test")):
        for fd in splits.get(k, []) if k else []:
            out[str(fd)] = name
    return out


def group_of(dataset: str, frame_dir: str) -> str:
    """Grouping unit for leakage-free splits: the performer for NTU, the video otherwise."""
    m = re.search(r"P(\d{3})", frame_dir) if dataset.startswith("ntu") else None
    return f"{dataset}:P{m.group(1)}" if m else f"{dataset}:{frame_dir}"


def decompress_k400(anno: dict, kpfiles: Path, cache: dict) -> dict | None:
    """Kinetics-400 annotations point to a keypoint file; poses are a flat list with frame_inds.
    Rebuild keypoint [M,T,17,2] / keypoint_score [M,T,17], persons sorted by box score per frame."""
    raw = anno.get("raw_file")
    if not raw:
        return anno if "keypoint" in anno else None
    f = kpfiles / Path(str(raw)).name
    if f not in cache:
        if not f.exists():
            return None
        cache.clear()  # keep one file in memory at a time
        cache[f] = load_pickle(f)
    kp = cache[f].get(anno["frame_dir"])
    if kp is None:
        return None
    kp = np.asarray(kp, dtype=np.float32)  # [N,17,3]
    fi = np.asarray(anno["frame_inds"]).astype(int)
    bs = np.asarray(anno.get("box_score", np.ones(len(fi))), dtype=np.float32)
    total = int(anno.get("total_frames", fi.max() + 1 if len(fi) else 0))
    if not len(fi) or total <= 0:
        return None
    m = int(Counter(fi.tolist()).most_common(1)[0][1])
    out_kp = np.zeros((m, total, 17, 2), np.float32)
    out_sc = np.zeros((m, total, 17), np.float32)
    slot = Counter()
    for j in np.lexsort((-bs, fi)):  # frame order, then best box first
        fr = int(fi[j])
        if fr >= total:
            continue
        s = slot[fr]
        slot[fr] += 1
        out_kp[s, fr] = kp[j, :, :2]
        out_sc[s, fr] = kp[j, :, 2]
    return {**anno, "keypoint": out_kp, "keypoint_score": out_sc}


def to_window(kp: np.ndarray, score: np.ndarray, start: int, n: int, fps: float) -> dict:
    """kp [P,T,17,2], score [P,T,17] -> live window dict (t, kp [n,P,17,3], bbox [n,P,4])."""
    k = kp[:, start:start + n].transpose(1, 0, 2, 3)  # [n,P,17,2]
    s = score[:, start:start + n].transpose(1, 0, 2)  # [n,P,17]
    vis = s >= 0.3
    big = np.where(vis[..., None], k, np.nan)
    with np.errstate(all="ignore"):
        lo = np.nanmin(big, axis=2)
        hi = np.nanmax(big, axis=2)
    lo, hi = np.nan_to_num(lo), np.nan_to_num(hi)
    bbox = np.concatenate([lo, hi], -1).astype(np.float32)  # [n,P,4]
    return {"t": np.arange(len(k), dtype=np.float64) / fps,
            "kp": np.concatenate([k, s[..., None]], -1).astype(np.float32), "bbox": bbox}


def window_starts(total: int, win: int, k: int) -> list[int]:
    if total <= win:
        return [0]
    return sorted({int(round((total - win) * (i + 1) / (k + 1))) for i in range(k)})


def person_order(score: np.ndarray) -> np.ndarray:
    return np.argsort(-score.mean(axis=(1, 2)))


def iter_windows(dataset: str, data: dict, task: str, *, windows_per_clip: int = 3, fps: float = DEFAULT_FPS,
                 class_names: list[str] | None = None, kpfiles: Path | None = None
                 ) -> Iterator[tuple[dict, str, str, str, str]]:
    """Yield (window, label, split, group, clip) for every usable clip of `task`."""
    splits = split_of(data)
    allowed = set(taxonomy_labels(task))
    win = int(round(WINDOW_SECONDS * fps))
    kcache: dict = {}
    for anno in data["annotations"]:
        fd = str(anno["frame_dir"])
        try:
            key = sources.class_name(dataset, int(anno["label"]), class_names)
        except (IndexError, ValueError):
            continue
        hit = sources.lookup(dataset, key)
        if not hit or hit[0] != task or hit[1] not in allowed:
            continue
        if kpfiles is not None:
            anno = decompress_k400(anno, kpfiles, kcache)
            if anno is None:
                continue
        kp = np.asarray(anno["keypoint"], dtype=np.float32)
        sc = np.asarray(anno.get("keypoint_score", np.ones(kp.shape[:3])), dtype=np.float32)
        if kp.ndim != 4 or kp.shape[2] != 17 or kp.shape[1] < 2:
            continue
        order = person_order(sc)
        need = 1 if task == "action" else 2
        if len(order) < need:
            continue
        kp, sc = kp[order[:need]], sc[order[:need]]
        if (sc.mean(axis=(1, 2)) < 0.15).any():  # a person barely detected: not usable
            continue
        split = splits.get(fd, "train")
        group = group_of(dataset, fd)
        for s in window_starts(kp.shape[1], win, windows_per_clip):
            yield to_window(kp, sc, s, win, fps), hit[1], split, group, fd


def synthetic_pairs(singles: list[dict], n: int, rng: np.random.Generator) -> list[dict]:
    """no_interaction pairs: two people from different single-person clips, side by side, 1-4 body widths apart.
    The interaction model needs negatives and NTU's two-person clips are all interactions."""
    out = []
    if len(singles) < 2:
        return out
    for _ in range(n):
        a, b = rng.choice(len(singles), 2, replace=False)
        wa, wb = singles[a], singles[b]
        m = min(len(wa["t"]), len(wb["t"]))
        ka, kb = wa["kp"][:m].copy(), wb["kp"][:m].copy()
        ba, bb = wa["bbox"][:m].copy(), wb["bbox"][:m].copy()
        ha = float(np.median(ba[:, 0, 3] - ba[:, 0, 1])) or 100.0
        hb = float(np.median(bb[:, 0, 3] - bb[:, 0, 1])) or 100.0
        sb = ha / max(hb, 1.0)  # same apparent size
        cxa = float(np.median((ba[:, 0, 0] + ba[:, 0, 2]) / 2))
        cxb, cyb = float(np.median((bb[:, 0, 0] + bb[:, 0, 2]) / 2)), float(np.median(bb[:, 0, 3]))
        gap = ha * rng.uniform(0.6, 2.0) * rng.choice([-1, 1])
        dy = float(np.median(ba[:, 0, 3])) - cyb * sb + ha * rng.uniform(-0.1, 0.1)
        kb[..., 0] = (kb[..., 0] - cxb) * sb + cxa + gap
        kb[..., 1] = kb[..., 1] * sb + dy
        bb[..., [0, 2]] = (bb[..., [0, 2]] - cxb) * sb + cxa + gap
        bb[..., [1, 3]] = bb[..., [1, 3]] * sb + dy
        out.append({"t": wa["t"][:m], "kp": np.concatenate([ka, kb], 1), "bbox": np.concatenate([ba, bb], 1)})
    return out


def build_cache(dataset: str, pkl: Path, cache_dir: Path, task: str, *, windows_per_clip: int = 3,
                fps: float = DEFAULT_FPS, class_names: list[str] | None = None, kpfiles: Path | None = None,
                neg_pairs: int = 0, seed: int = 0, data: dict | None = None) -> Path | None:
    data = data if data is not None else load_pickle(pkl)
    X, y, split, group, clip = [], [], [], [], []
    singles: dict[str, list[dict]] = {"train": [], "test": []}
    rng = np.random.default_rng(seed)
    for w, label, sp, g, fd in iter_windows(dataset, data, task, windows_per_clip=windows_per_clip, fps=fps,
                                            class_names=class_names, kpfiles=kpfiles):
        X.append(stgcn_input(w).astype(np.float16))
        y.append(label), split.append(sp), group.append(g), clip.append(fd)
    if task == "interaction" and neg_pairs > 0:
        for w, _, sp, g, fd in iter_windows(dataset, data, "action", windows_per_clip=1, fps=fps,
                                            class_names=class_names, kpfiles=kpfiles):
            if rng.random() < 0.5:
                singles[sp].append(w)
        for sp, frac in (("train", 0.8), ("test", 0.2)):
            for k, w in enumerate(synthetic_pairs(singles[sp], int(neg_pairs * frac), rng)):
                X.append(stgcn_input(w).astype(np.float16))
                y.append("no_interaction"), split.append(sp), group.append(f"{dataset}:synthetic"), clip.append(f"syn{sp}{k}")
    if not X:
        log.warning("%s: no %s windows", dataset, task)
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{dataset}_{task}.npz"
    np.savez(out, X=np.stack(X), label=np.array(y), split=np.array(split), group=np.array(group),
             clip=np.array(clip))
    counts = Counter(zip(y, split))
    log.info("%s %s: %d windows -> %s", dataset, task, len(X), out)
    for lab in sorted(set(y)):
        log.info("  %-22s train %6d  test %6d", lab, counts[(lab, "train")], counts[(lab, "test")])
    return out


def local_cache(cache_dir: Path, task: str) -> Path | None:
    """Our own labelled windows (recordings, reviewed events, imported videos) as one more cache file.
    Their train/holdout split is the app's permanent group split."""
    import app.models  # noqa: F401
    from app.db import Base, engine
    from app.ml.learning.dataset import load_split

    Base.metadata.create_all(engine)
    allowed = set(taxonomy_labels(task))
    X, y, split, group, clip = [], [], [], [], []
    for sp, name in (("train", "train"), ("holdout", "test")):
        for s, w in load_split(task, sp):
            if s.label in allowed:
                X.append(stgcn_input(w).astype(np.float16))
                y.append(s.label), split.append(name), group.append(f"local:{s.group}"), clip.append(str(s.id))
    if not X:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"local_{task}.npz"
    np.savez(out, X=np.stack(X), label=np.array(y), split=np.array(split), group=np.array(group), clip=np.array(clip))
    log.info("local %s: %d windows -> %s", task, len(X), out)
    return out
