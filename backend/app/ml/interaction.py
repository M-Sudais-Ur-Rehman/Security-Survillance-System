"""Human-human interaction detection from tracked person boxes + actions (rule fallback; the learned
interaction model in app/ml/learning/live.py takes over once one is trained).

- interaction: two people close together (gap < 0.5 body heights) for > 2 s
- fight:       close, at a similar depth, and showing aggressive cues for most of the last
               FIGHT_MIN_SECONDS: someone punching, or both moving fast *relative to each other*
               (two people running side by side, or passing each other in the image, is not a fight)
- approach:    one person closing distance on another quickly
"""
import math
import time
from collections import defaultdict, deque

from .types import DetectedEvent, Detection

FIGHT_MIN_SECONDS = 1.0    # aggressive cues must persist this long (single-frame label flips do not count)
FIGHT_MIN_FRACTION = 0.6   # ... in at least this fraction of the analysed frames
MIN_HEIGHT_RATIO = 0.7     # boxes of very different height are at different depths: only 2D overlap
REL_SPEED_FAST = 1.2       # body-heights/s of relative motion that counts as "moving fast at each other"


class InteractionDetector:
    def __init__(self, close_ratio: float = 0.5, min_seconds: float = 2.0) -> None:
        self.close_ratio = close_ratio
        self.min_seconds = min_seconds
        self.close_since: dict[tuple[int, int], float] = {}
        self.last_dist: dict[tuple[int, int], tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))
        self.last_center: dict[int, tuple[float, float, float, float]] = {}  # track -> (t, x, y, height)
        self.cues: dict[tuple[int, int], deque] = defaultdict(lambda: deque(maxlen=64))

    def _velocity(self, d: Detection, now: float) -> tuple[float, float] | None:
        prev = self.last_center.get(d.track_id)
        cx, cy = d.center
        self.last_center[d.track_id] = (now, cx, cy, d.height)
        if not prev or not 0 < now - prev[0] < 1.0:
            return None
        h = max((d.height + prev[3]) / 2, 1.0)
        return (cx - prev[1]) / h / (now - prev[0]), (cy - prev[2]) / h / (now - prev[0])

    def _sustained(self, key: tuple[int, int], now: float, cue: bool) -> bool:
        hist = self.cues[key]
        hist.append((now, cue))
        while hist and now - hist[0][0] > FIGHT_MIN_SECONDS * 1.5:
            hist.popleft()
        if not hist or now - hist[0][0] < FIGHT_MIN_SECONDS * 0.9:
            return False
        return sum(c for _, c in hist) / len(hist) >= FIGHT_MIN_FRACTION

    def __call__(self, dets: list[Detection], now: float | None = None) -> list[DetectedEvent]:
        now = now or time.time()
        events: list[DetectedEvent] = []
        seen = set()
        vel = {d.track_id: self._velocity(d, now) for d in dets}
        for i, a in enumerate(dets):
            for b in dets[i + 1:]:
                key = tuple(sorted((a.track_id, b.track_id)))
                seen.add(key)
                scale = (a.height + b.height) / 2
                dist = math.dist(a.center, b.center) / max(scale, 1)
                prev_t, prev_d = self.last_dist[key]
                self.last_dist[key] = (now, dist)
                if prev_t and now - prev_t < 1.0 and (prev_d - dist) / (now - prev_t + 1e-6) > 1.0 and dist < 1.5:
                    events.append(DetectedEvent("interaction", "approach", 0.6, data={"tracks": list(key), "dist": round(dist, 2)}))
                same_depth = min(a.height, b.height) / max(a.height, b.height, 1.0) >= MIN_HEIGHT_RATIO
                if dist < 1.0 + self.close_ratio and same_depth:
                    start = self.close_since.setdefault(key, now)
                    va, vb = vel.get(a.track_id), vel.get(b.track_id)
                    rel = math.dist(va, vb) if va and vb else 0.0
                    cue = bool({"punching", "kicking"} & {a.action, b.action}) or \
                        (a.action == b.action == "running" and rel > REL_SPEED_FAST)
                    if self._sustained(key, now, cue):
                        events.append(DetectedEvent("interaction", "fight", 0.7,
                                                    data={"tracks": list(key), "relative_speed": round(rel, 2)}))
                    elif not cue and now - start >= self.min_seconds:
                        events.append(DetectedEvent("interaction", "interaction", 0.8,
                                                    data={"tracks": list(key), "seconds": round(now - start, 1)}))
                else:
                    self.close_since.pop(key, None)
                    self.cues.pop(key, None)
        for key in list(self.close_since):
            if key not in seen:
                del self.close_since[key]
        for key in list(self.cues):
            if key not in seen:
                del self.cues[key]
        live = {d.track_id for d in dets}
        for tid in [t for t, v in self.last_center.items() if t not in live and now - v[0] > 5]:
            del self.last_center[tid]
        return events
