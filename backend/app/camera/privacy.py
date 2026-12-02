"""Privacy protection (GDPR-style, standard in commercial VMS):

* privacy zones: operator-drawn polygons (normalised 0-1 coordinates) that are blacked out in the
  live view, recordings and snapshots AND ignored by the detectors (e.g. a neighbour's window,
  a public street, a toilet door);
* face anonymisation: faces of people who are not enrolled ("unknown") or of everyone ("all")
  are pixelated in the live view, recordings and snapshots. Recognition still runs on the
  original frame, so watch-list matches keep working.

Face boxes come from the latest analysed frame and are enlarged a bit, because the live view runs
at the camera rate while analysis runs slower.
"""
from __future__ import annotations

import cv2
import numpy as np

BLUR_MODES = ("off", "unknown", "all")


class PrivacyFilter:
    def __init__(self, masks: list | None = None, blur_faces: str = "off") -> None:
        self.masks: list[list[list[float]]] = []
        self.blur_faces = "off"
        self._mask_cache: dict[tuple[int, int], np.ndarray] = {}
        self.configure(masks or [], blur_faces)

    def configure(self, masks: list, blur_faces: str) -> None:
        self.masks = [[[float(x), float(y)] for x, y in poly] for poly in masks if len(poly) >= 3]
        self.blur_faces = blur_faces if blur_faces in BLUR_MODES else "off"
        self._mask_cache.clear()

    @property
    def active(self) -> bool:
        return bool(self.masks) or self.blur_faces != "off"

    def _mask(self, w: int, h: int) -> np.ndarray:
        key = (w, h)
        if key not in self._mask_cache:
            m = np.zeros((h, w), np.uint8)
            for poly in self.masks:
                pts = np.array([[x * w, y * h] for x, y in poly], np.int32)
                cv2.fillPoly(m, [pts], 255)
            self._mask_cache[key] = m
        return self._mask_cache[key]

    def mask_zones(self, img: np.ndarray) -> np.ndarray:
        """Black out privacy zones (returns a copy when anything is masked)."""
        if not self.masks:
            return img
        h, w = img.shape[:2]
        out = img.copy()
        out[self._mask(w, h) > 0] = 0
        return out

    def faces_to_blur(self, dets: list[dict]) -> list[list[float]]:
        """Normalised face boxes from detection messages that must be anonymised."""
        if self.blur_faces == "off":
            return []
        return [d["face_bbox"] for d in dets if d.get("face_bbox") and (self.blur_faces == "all" or not d.get("person_id"))]

    @staticmethod
    def pixelate(img: np.ndarray, boxes: list[list[float]], grow: float = 0.3) -> np.ndarray:
        h, w = img.shape[:2]
        for x1, y1, x2, y2 in boxes:
            bw, bh = (x2 - x1) * w, (y2 - y1) * h
            a = int(max(0, x1 * w - grow * bw)); b = int(max(0, y1 * h - grow * bh))
            c = int(min(w, x2 * w + grow * bw)); d = int(min(h, y2 * h + grow * bh))
            if c - a < 2 or d - b < 2:
                continue
            roi = img[b:d, a:c]
            small = cv2.resize(roi, (max(1, (c - a) // 12), max(1, (d - b) // 12)), interpolation=cv2.INTER_LINEAR)
            img[b:d, a:c] = cv2.resize(small, (c - a, d - b), interpolation=cv2.INTER_NEAREST)
        return img
