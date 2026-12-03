"""Camera tamper / sabotage detection (standard VMS feature).

Compares each analysed frame (as a 64x48 grey thumbnail, ~0.1 ms) with a slowly learned
reference view of the scene and raises an event when, for TAMPER_PERSIST_SECONDS:

  covered    lens blocked, sprayed or pointed at a wall: the image became nearly uniform
             compared with the learned scene (hand, cloth, tape, phone lying face down)
  defocused  the image lost most of its detail compared with the learned scene (lens smeared,
             focus ring turned, condensation)
  moved      the view no longer matches the learned scene (camera knocked or turned away);
             people walking through the frame do not trigger it because most of the
             background still matches
  (cleared   the camera returned to normal after one of the above)

Handheld phones move all the time, so for phones only covered/defocused are checked.
After a sustained "moved", the new view is re-learned after RELEARN_SECONDS so a camera that was
re-aimed on purpose stops alarming.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..ml.types import DetectedEvent

THUMB = (64, 48)


def _thumb(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.GaussianBlur(small, (3, 3), 0)


def _detail(img: np.ndarray) -> float:
    """Contrast-normalised detail: Laplacian energy / intensity variance on a 160 px image.
    Unlike raw sharpness it does not drop when the scene just gets darker (nightfall)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (160, max(1, int(h * 160 / w))), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(cv2.Laplacian(small, cv2.CV_32F).var() / (small.var() + 1.0))


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-6 else 0.0


class TamperDetector:
    def __init__(self, check_moved: bool = True, persist: float = 4.0, relearn: float = 30.0,
                 learn_seconds: float = 10.0) -> None:
        self.check_moved = check_moved
        self.persist = persist
        self.relearn = relearn
        self.learn_seconds = learn_seconds
        self.ref: np.ndarray | None = None
        self.ref_std = 0.0
        self.ref_sharp = 0.0
        self.started: float | None = None
        self.pending: dict[str, float] = {}   # condition -> since
        self.state: str | None = None         # active tamper kind
        self.state_since = 0.0
        self.last_sample = 0.0
        self.last_scores: dict[str, float] = {}

    @property
    def learned(self) -> bool:
        return self.ref is not None and self.started is not None and self.last_sample - self.started >= self.learn_seconds

    def _learn(self, thumb: np.ndarray, sharp: float, alpha: float) -> None:
        if self.ref is None:
            self.ref, self.ref_std, self.ref_sharp = thumb.copy(), float(thumb.std()), sharp
            return
        self.ref = (1 - alpha) * self.ref + alpha * thumb
        self.ref_std = (1 - alpha) * self.ref_std + alpha * float(thumb.std())
        self.ref_sharp = (1 - alpha) * self.ref_sharp + alpha * sharp

    def update(self, img: np.ndarray, now: float, min_interval: float = 0.5) -> list[DetectedEvent]:
        if now - self.last_sample < min_interval:
            return []
        self.last_sample = now
        if self.started is None:
            self.started = now
        thumb = _thumb(img)
        std = float(thumb.std())
        sharpness = _detail(img)
        if not self.learned:
            self._learn(thumb, sharpness, alpha=0.2)
            return []

        ncc = _ncc(thumb, self.ref)
        uniform = std < max(6.0, 0.3 * self.ref_std)
        conditions = {
            # nearly uniform image AND the scene structure is gone (a dark but intact scene at night
            # keeps its structure, so its correlation with the reference stays high)
            "covered": self.ref_std > 12 and uniform and ncc < 0.5,
            # contrast-normalised detail collapsed while the layout is still roughly there
            "defocused": self.ref_sharp > 0.05 and sharpness < 0.25 * self.ref_sharp and not uniform and ncc >= 0.35,
            "moved": self.check_moved and self.ref_std > 12 and ncc < 0.35 and not uniform,
        }
        self.last_scores = {"ncc": round(ncc, 2), "std": round(std, 1), "ref_std": round(self.ref_std, 1),
                            "sharp_ratio": round(sharpness / self.ref_sharp, 2) if self.ref_sharp else None}
        events: list[DetectedEvent] = []
        active = next((k for k in ("covered", "defocused", "moved") if conditions[k]), None)
        for k, on in conditions.items():
            if on:
                self.pending.setdefault(k, now)
            else:
                self.pending.pop(k, None)

        if self.state is None:
            if active and now - self.pending[active] >= self.persist:
                self.state, self.state_since = active, now
                events.append(DetectedEvent("tamper", active, 0.9, data=dict(self.last_scores)))
            elif not active:
                self._learn(thumb, sharpness, alpha=0.02)  # slow drift: daylight changes, parked cars
        else:
            if not conditions[self.state]:
                # back to normal (or to the learned view)
                events.append(DetectedEvent("tamper", "cleared", 1.0, data={"was": self.state, "seconds": round(now - self.state_since)}))
                self.state = None
            elif self.state == "moved" and now - self.state_since >= self.relearn:
                self.ref, self.ref_std, self.ref_sharp = thumb.copy(), std, sharpness  # accept the new view
                events.append(DetectedEvent("tamper", "cleared", 1.0, data={"was": "moved", "relearned": True}))
                self.state = None
                self.pending.clear()
        return events
