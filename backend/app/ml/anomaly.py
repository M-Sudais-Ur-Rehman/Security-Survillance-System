"""Scene-level anomaly rules on top of tracks + actions.

loitering : same track in view > LOITER_SECONDS with little net movement
fall      : a track's action is falling / lying after being upright
running   : anyone running (often abnormal indoors)
crowd     : more than CROWD_SIZE people in view
"""
import math
import time

from .types import DetectedEvent, Detection

LOITER_SECONDS = 30.0
CROWD_SIZE = 5
IDLE_ACTIONS = {"standing", "sitting", "walking", "unknown"}


class AnomalyDetector:
    def __init__(self) -> None:
        self.first_seen: dict[int, tuple[float, tuple[float, float], float]] = {}
        self.prev_action: dict[int, str] = {}

    def __call__(self, dets: list[Detection], now: float | None = None) -> list[DetectedEvent]:
        now = now or time.time()
        events: list[DetectedEvent] = []
        for d in dets:
            t0, c0, h0 = self.first_seen.setdefault(d.track_id, (now, d.center, d.height))
            moved = math.dist(c0, d.center) / max(h0, 1)
            # only "idle" people loiter: someone punching / falling in place must not be reported as loitering
            if now - t0 > LOITER_SECONDS and moved < 1.0 and d.action in IDLE_ACTIONS:
                events.append(DetectedEvent("anomaly", "loitering", 0.7, d.track_id, d.person_id,
                                            {"seconds": round(now - t0)}))
            prev = self.prev_action.get(d.track_id)
            if d.action == "falling" or (d.action == "lying" and prev in {"standing", "walking", "running"}):
                events.append(DetectedEvent("anomaly", "fall", 0.8, d.track_id, d.person_id))
            if d.action == "running":
                events.append(DetectedEvent("anomaly", "running", 0.6, d.track_id, d.person_id))
            self.prev_action[d.track_id] = d.action
        if len(dets) > CROWD_SIZE:
            events.append(DetectedEvent("anomaly", "crowd", 0.7, data={"count": len(dets)}))
        live = {d.track_id for d in dets}
        for tid in [t for t, (ts, *_r) in self.first_seen.items() if t not in live and now - ts > 120]:
            self.first_seen.pop(tid, None)
            self.prev_action.pop(tid, None)
        return events
