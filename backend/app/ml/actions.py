"""Rule-based action recognition from pose keypoints + track motion.

Actions: standing, walking, running, sitting, lying, falling, hands_up, punching/kicking (fast limb).
Good enough for a demo; day-6 stretch goal is a small classifier on keypoint sequences
(see docs/ARCHITECTURE.md section 5.3).
"""
import math
import time
from collections import defaultdict, deque

import numpy as np

from .types import (L_ANKLE, L_HIP, L_SHOULDER, L_WRIST, NOSE, R_ANKLE, R_HIP, R_SHOULDER, R_WRIST, Detection)

HISTORY_SECONDS = 3.0


def _pt(kp, i, min_vis=0.4):
    return kp[i, :2] if kp is not None and kp[i, 2] >= min_vis else None


def _mid(a, b):
    return (a + b) / 2 if a is not None and b is not None else (a if a is not None else b)


PUNCH_WRIST_SPEED = 3.0  # body-heights/s


class ActionRecognizer:
    def __init__(self) -> None:
        # track_id -> deque[(t, cx, cy, box_h, hip_y, wrists)]
        self.history: dict[int, deque] = defaultdict(lambda: deque(maxlen=64))

    def speed(self, tid: int, window: float = 1.0) -> float:
        """Centre speed in body-heights per second (scale-invariant)."""
        h = self.history[tid]
        if len(h) < 2:
            return 0.0
        now = h[-1][0]
        old = next((s for s in h if now - s[0] <= window), h[0])
        dt = now - old[0]
        if dt <= 0:
            return 0.0
        dist = math.hypot(h[-1][1] - old[1], h[-1][2] - old[2])
        return dist / max(h[-1][3], 1.0) / dt

    def wrist_speed(self, tid: int, back: int = 0) -> float:
        """Fastest wrist speed relative to the body centre (body-heights/s) between samples -2-back and -1-back.

        Whole-body motion is subtracted so a person walking or a camera panning does not look like a punch."""
        h = self.history[tid]
        if len(h) < 2 + back:
            return 0.0
        cur, prev = h[-1 - back], h[-2 - back]
        if cur[5] is None or prev[5] is None:
            return 0.0
        dt = max(cur[0] - prev[0], 1e-3)
        body = np.array([cur[1] - prev[1], cur[2] - prev[2]])
        d = float(np.max(np.linalg.norm((cur[5] - prev[5]) - body, axis=1)))
        return d / max(cur[3], 1.0) / dt

    def punching(self, tid: int) -> bool:
        """Fast wrist motion in two consecutive intervals: one-frame keypoint jitter (small or blurred people)
        no longer reads as a punch."""
        return self.wrist_speed(tid) > PUNCH_WRIST_SPEED and self.wrist_speed(tid, 1) > PUNCH_WRIST_SPEED * 0.6

    def __call__(self, dets: list[Detection], now: float | None = None) -> None:
        now = now or time.time()
        for d in dets:
            kp = d.keypoints
            hip = _mid(_pt(kp, L_HIP), _pt(kp, R_HIP))
            wrists = None
            lw, rw = _pt(kp, L_WRIST), _pt(kp, R_WRIST)
            if lw is not None and rw is not None:
                wrists = np.stack([lw, rw])
            cx, cy = d.center
            self.history[d.track_id].append((now, cx, cy, d.height, None if hip is None else float(hip[1]), wrists))
            d.action = self.classify(d)
        # forget old tracks
        for tid in [t for t, h in self.history.items() if now - h[-1][0] > HISTORY_SECONDS * 3]:
            del self.history[tid]

    def classify(self, d: Detection) -> str:
        kp = d.keypoints
        x1, y1, x2, y2 = d.bbox
        w, h = x2 - x1, y2 - y1
        sh = _mid(_pt(kp, L_SHOULDER), _pt(kp, R_SHOULDER))
        hip = _mid(_pt(kp, L_HIP), _pt(kp, R_HIP))
        ank = _mid(_pt(kp, L_ANKLE), _pt(kp, R_ANKLE))
        nose = _pt(kp, NOSE)
        lw, rw = _pt(kp, L_WRIST), _pt(kp, R_WRIST)

        # Torso angle from vertical (0 = upright, 90 = horizontal)
        torso_angle = None
        if sh is not None and hip is not None:
            v = sh - hip
            torso_angle = abs(math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-6)))

        hist = self.history[d.track_id]
        # Falling: hip dropped by > 0.4 body heights within ~1s and body now wide/horizontal
        hips = [(t, hy) for t, *_rest in hist for hy in [_rest[3]] if hy is not None]
        if len(hips) >= 3 and hips[-1][0] - hips[0][0] > 0.3:
            recent = [hy for t, hy in hips if hips[-1][0] - t <= 1.0]
            legs_seen = any(_pt(kp, j) is not None for j in (13, 14, 15, 16))
            # sitting down also drops the hips fast, but the torso stays upright: a fall tilts the body
            tilted = torso_angle > 45 if torso_angle is not None else (w > h and legs_seen)
            if recent and (recent[-1] - min(recent)) / max(h, 1) > 0.4 and tilted:
                return "falling"
        # wide box = lying only if the body is really in view (hips + a knee/ankle): people cut off by the
        # frame edge or a desk also give wide boxes
        legs = any(_pt(kp, j) is not None for j in (13, 14, 15, 16))
        if (w > h * 1.2 and hip is not None and legs) or (torso_angle is not None and torso_angle > 65):
            return "lying"
        if nose is not None and lw is not None and rw is not None and lw[1] < nose[1] and rw[1] < nose[1]:
            return "hands_up"
        if self.punching(d.track_id):
            return "punching"
        if hip is not None and ank is not None and sh is not None:
            torso = np.linalg.norm(sh - hip)
            leg = abs(ank[1] - hip[1])
            if torso > 0 and leg / torso < 0.75:
                return "sitting"
        spd = self.speed(d.track_id)
        if spd > 1.2:
            return "running"
        if spd > 0.25:
            return "walking"
        return "standing"
