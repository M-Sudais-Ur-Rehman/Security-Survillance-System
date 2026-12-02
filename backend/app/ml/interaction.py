"""Human-human interaction detection from tracked person boxes + actions.

- interaction: two people close together (gap < 0.5 body heights) for > 2 s
- fight:       close together and at least one is 'punching' or both moving fast
- approach:    one person closing distance on another quickly
"""
import math
import time
from collections import defaultdict

from .types import DetectedEvent, Detection


class InteractionDetector:
    def __init__(self, close_ratio: float = 0.5, min_seconds: float = 2.0) -> None:
        self.close_ratio = close_ratio
        self.min_seconds = min_seconds
        self.close_since: dict[tuple[int, int], float] = {}
        self.last_dist: dict[tuple[int, int], tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))

    def __call__(self, dets: list[Detection], now: float | None = None) -> list[DetectedEvent]:
        now = now or time.time()
        events: list[DetectedEvent] = []
        seen = set()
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
                if dist < 1.0 + self.close_ratio:
                    start = self.close_since.setdefault(key, now)
                    aggressive = {"punching"} & {a.action, b.action} or (a.action == b.action == "running")
                    if aggressive:
                        events.append(DetectedEvent("interaction", "fight", 0.7, data={"tracks": list(key)}))
                    elif now - start >= self.min_seconds:
                        events.append(DetectedEvent("interaction", "interaction", 0.8,
                                                    data={"tracks": list(key), "seconds": round(now - start, 1)}))
                else:
                    self.close_since.pop(key, None)
        for key in list(self.close_since):
            if key not in seen:
                del self.close_since[key]
        return events
