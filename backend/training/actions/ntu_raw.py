"""NTU RGB+D 60/120 raw Kinect skeletons (.skeleton files, read straight from the release zips) -> the
same {"split", "annotations"} structure as the 2-D skeleton pickles, in COCO-17 pixel coordinates.

The release zips (nturgbd_skeletons_s001_to_s017.zip, nturgbd_skeletons_s018_to_s032.zip) hold one
text file per clip. Each joint carries its Kinect colour-camera pixel position (colorX, colorY), so no
camera calibration is needed. Kinect v2 has 25 joints and no eyes / ears: those COCO points are placed
around the head from the shoulder width and given a lower score, which the live model treats as less
certain. Annotations are produced lazily, so a 10 GB release never has to fit in memory or be extracted.

Official cross-subject split (Liu et al., TPAMI 2019): the training performers are listed in XSUB_TRAIN.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np

XSUB_TRAIN = {1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38, 45, 46, 47, 49, 50, 52, 53,
              54, 55, 56, 57, 58, 59, 70, 74, 78, 80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103}
# COCO index -> Kinect v2 joint index (body joints only)
COCO_FROM_KINECT = {5: 4, 6: 8, 7: 5, 8: 9, 9: 6, 10: 10, 11: 12, 12: 16, 13: 13, 14: 17, 15: 14, 16: 18}
HEAD, NECK = 3, 2
NAME = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})")


def parse_skeleton(text: str) -> dict[str, np.ndarray]:
    """{body_id: [T, 25, 3] (colorX, colorY, tracking 0/1/2)} with NaN rows for frames the body is absent."""
    it = iter(text.split())
    n_frames = int(next(it))
    bodies: dict[str, np.ndarray] = {}
    for f in range(n_frames):
        for _ in range(int(next(it))):
            body_id = next(it)
            for _ in range(9):
                next(it)
            n_j = int(next(it))
            arr = bodies.setdefault(body_id, np.full((n_frames, 25, 3), np.nan, np.float32))
            for j in range(n_j):
                v = [next(it) for _ in range(12)]
                if j < 25:
                    arr[f, j] = (float(v[5]), float(v[6]), float(v[11]))
    return bodies


def to_coco(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[T,25,3] Kinect -> keypoint [T,17,2], score [T,17]."""
    T = len(k)
    kp = np.zeros((T, 17, 2), np.float32)
    sc = np.zeros((T, 17), np.float32)
    present = np.isfinite(k[:, :, 0])
    track = np.where(present, k[:, :, 2], 0)
    conf = np.where(track >= 2, 0.95, np.where(track >= 1, 0.5, 0.0)).astype(np.float32)
    xy = np.nan_to_num(k[:, :, :2])
    for c, j in COCO_FROM_KINECT.items():
        kp[:, c], sc[:, c] = xy[:, j], conf[:, j]
    head, neck = xy[:, HEAD], xy[:, NECK]
    lr = xy[:, 4] - xy[:, 8]  # right shoulder -> left shoulder: works whichever way the person faces
    up = head - neck
    face = conf[:, HEAD] * 0.7
    kp[:, 0], sc[:, 0] = head + 0.15 * up, conf[:, HEAD]  # nose a bit above the head centre
    for c, side, lift in ((1, 0.15, 0.25), (2, -0.15, 0.25), (3, 0.3, 0.0), (4, -0.3, 0.0)):
        kp[:, c] = head + side * lr + lift * up
        sc[:, c] = face
    return kp, sc


def clip_annotation(name: str, text: str, max_people: int = 2) -> dict | None:
    m = NAME.search(name)
    if not m:
        return None
    bodies = parse_skeleton(text)
    if not bodies:
        return None
    # keep the bodies seen longest / moving most (Kinect sometimes adds ghost bodies)
    def rank(a: np.ndarray) -> float:
        ok = np.isfinite(a[:, 0, 0])
        motion = np.nanstd(a[ok, :, :2]) if ok.sum() > 1 else 0.0
        return ok.sum() * (1.0 + float(motion))
    chosen = sorted(bodies.values(), key=rank, reverse=True)[:max_people]
    T = len(chosen[0])
    kps, scs = zip(*(to_coco(a) for a in chosen))
    return {"frame_dir": m.group(0), "label": int(m.group(5)) - 1, "total_frames": T, "img_shape": (1080, 1920),
            "original_shape": (1080, 1920), "keypoint": np.stack(kps), "keypoint_score": np.stack(scs)}


class RawAnnotations:
    """Re-iterable, lazy list of annotations read from one or more NTU skeleton zips (or folders)."""

    def __init__(self, paths: list[Path], max_actions: int = 120) -> None:
        self.paths, self.max_actions = paths, max_actions

    def _files(self) -> Iterator[tuple[str, callable]]:
        for p in self.paths:
            if p.is_dir():
                for f in sorted(p.rglob("*.skeleton")):
                    yield f.name, (lambda f=f: f.read_text(errors="ignore"))
            else:
                with zipfile.ZipFile(p) as z:
                    for n in sorted(z.namelist()):
                        if n.endswith(".skeleton"):
                            yield n, (lambda n=n, z=z: z.read(n).decode(errors="ignore"))

    def names(self) -> list[str]:
        return [NAME.search(n).group(0) for n, _ in self._files() if NAME.search(n)]

    def __iter__(self):
        for name, read in self._files():
            m = NAME.search(name)
            if not m or int(m.group(5)) > self.max_actions:
                continue
            try:
                a = clip_annotation(name, read())
            except (StopIteration, ValueError):
                continue  # the release has a few empty / truncated files
            if a is not None:
                yield a


def load(paths: list[Path], ntu60: bool = False) -> dict:
    ann = RawAnnotations(paths, 60 if ntu60 else 120)
    names = ann.names()
    split = {"xsub_train": [], "xsub_val": []}
    for n in names:
        split["xsub_train" if int(NAME.search(n).group(3)) in XSUB_TRAIN else "xsub_val"].append(n)
    return {"split": split, "annotations": ann}
