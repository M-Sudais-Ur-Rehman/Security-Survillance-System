"""Per-person motion-blur gate.

A fast movement or a shaking handheld phone smears the person in one or two frames. YOLO still returns
keypoints for them, but they are guesses, and a guess that puts the hips low or moves them far is enough
for the rules to say "falling" or "running" (2026-12-17 live test, a close blurred shot read as running).

Sharpness = variance of the Laplacian of the person's crop (grey, scaled to a fixed height so near and far
people compare). It is judged against the same track's own median, so a camera that is always a bit soft is
not flagged all the time; only frames much blurrier than usual for that person are.
"""
from collections import deque

import cv2
import numpy as np

from ..config import settings
from .types import Detection

CROP_H = 96      # crop height used for the measure (cheap, and makes sizes comparable)
MIN_SAMPLES = 5  # frames of a track before it can be judged
KEEP = 30        # sharpness samples kept per track
FORGET = 300     # drop a track after this many frames without it
MAX_RUN = 5      # this many blurred frames in a row = the new normal (sustained fast motion, worse light)


def sharpness(img: np.ndarray, bbox) -> float | None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None
    crop = img[y1:y2, x1:x2]
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = CROP_H / crop.shape[0]
    crop = cv2.resize(crop, (max(8, int(crop.shape[1] * scale)), CROP_H), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(crop, cv2.CV_32F).var())


class BlurGate:
    def __init__(self, ratio: float | None = None) -> None:
        self.ratio = settings.blur_ratio if ratio is None else ratio
        self.samples: dict[int, deque] = {}
        self.seen: dict[int, int] = {}
        self.run: dict[int, int] = {}  # track -> blurred frames in a row
        self.frame = 0

    def __call__(self, img: np.ndarray, dets: list[Detection]) -> None:
        self.frame += 1
        for d in dets:
            if d.source != "body":
                continue
            s = sharpness(img, d.bbox)
            if s is None:
                continue
            buf = self.samples.setdefault(d.track_id, deque(maxlen=KEEP))
            self.seen[d.track_id] = self.frame
            blurred = len(buf) >= MIN_SAMPLES and s < self.ratio * float(np.median(buf))
            run = self.run.get(d.track_id, 0) + 1 if blurred else 0
            if run > MAX_RUN:  # a whole run, or the light dropped: judge against this from now on
                blurred, run = False, 0
                buf.clear()
            self.run[d.track_id] = run
            d.blurred = blurred
            if not blurred:  # keep the reference made of sharp frames only
                buf.append(s)
        for tid in [t for t, f in self.seen.items() if self.frame - f > FORGET]:
            self.samples.pop(tid, None)
            self.seen.pop(tid, None)
            self.run.pop(tid, None)
