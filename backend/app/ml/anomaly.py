"""Scene-level anomaly rules on top of tracks + actions.

loitering : same track in view > LOITER_SECONDS with little net movement
fall      : a track's action is falling / lying after being upright, or a person who was dropping fast
            vanishes inside the frame (pose models often lose people once they are lying on the floor)
running   : anyone running (often abnormal indoors)
crowd     : more than CROWD_SIZE people in view
"""
import math
import time
from collections import deque

from .actions import full_body
from .types import DetectedEvent, Detection

LOITER_SECONDS = 30.0
CROWD_SIZE = 5
IDLE_ACTIONS = {"standing", "sitting", "walking", "unknown"}
DROP_WINDOW = 1.2  # seconds of history used for the lost-after-drop fall check
DROP_MIN = 0.35  # downward centre movement in body heights within DROP_WINDOW
UPRIGHT_ACTIONS = {"standing", "walking", "running", "punching", "kicking", "hands_up"}
REAPPEAR_SECONDS = 4.0


class AnomalyDetector:
    def __init__(self) -> None:
        self.first_seen: dict[int, tuple[float, tuple[float, float], float]] = {}
        self.prev_action: dict[int, str] = {}
        self.motion: dict[int, deque] = {}  # track -> (t, cx, cy, w, h) for the lost-after-drop check
        self.reported_lost: set[int] = set()
        self.full_seen: dict[int, float] = {}  # track -> last time its hips and a knee were visible
        self.lost_upright: list[tuple[float, tuple[float, float], float]] = []  # (t, centre, height) of vanished upright people

    def _lost_after_drop(self, tid: int, now: float, size: tuple[int, int] | None) -> DetectedEvent | None:
        hist = self.motion.get(tid)
        if not hist or len(hist) < 2 or now - hist[-1][0] > 1.0:
            return None
        t1, cx, cy, w, h = hist[-1]
        if t1 - self.full_seen.get(tid, -1e9) > 1.0:
            return None  # only a head and shoulders were in view: leaving the frame says nothing about a fall
        if size is not None:  # left through the frame edge = walked out, not a fall
            W, H = size
            if cx - w / 2 < 0.02 * W or cx + w / 2 > 0.98 * W or cy + h / 2 > 0.98 * H:
                return None
        old = next((s for s in hist if t1 - s[0] <= DROP_WINDOW), hist[0])
        h0 = max(old[4], 1.0)
        drop = (cy - old[2]) / h0
        widened = (w / max(h, 1.0)) > 1.3 * (old[3] / h0)
        if drop > DROP_MIN and (widened or h < 0.75 * h0) or self.prev_action.get(tid) == "falling":
            return DetectedEvent("anomaly", "fall", 0.6, tid, None, {"reason": "lost_after_drop", "drop": round(drop, 2)})
        return None

    def __call__(self, dets: list[Detection], now: float | None = None,
                 size: tuple[int, int] | None = None) -> list[DetectedEvent]:
        now = now or time.time()
        events: list[DetectedEvent] = []
        live_ids = {d.track_id for d in dets}
        for tid in [t for t in self.motion if t not in live_ids and t not in self.reported_lost]:
            ev = self._lost_after_drop(tid, now, size)
            self.reported_lost.add(tid)
            if ev:
                events.append(ev)
            elif self.motion[tid] and self.prev_action.get(tid) in UPRIGHT_ACTIONS:
                _, cx, cy, _, h = self.motion[tid][-1]
                self.lost_upright.append((now, (cx, cy), h))
        self.lost_upright = [x for x in self.lost_upright if now - x[0] <= REAPPEAR_SECONDS]
        for d in dets:
            if d.track_id not in self.first_seen and d.action in ("lying", "falling") and self.lost_upright:
                # tracker lost an upright person and a new track now lies where they were: the same person fell
                near = [x for x in self.lost_upright if math.dist(x[1], d.center) < 1.5 * x[2]]
                if near:
                    self.lost_upright.remove(near[0])
                    events.append(DetectedEvent("anomaly", "fall", 0.7, d.track_id, d.person_id,
                                                {"reason": "reappeared_lying"}))
            if (d.keypoints is None and d.source == "body") or full_body(d.keypoints):  # box-only: no evidence against
                self.full_seen[d.track_id] = now
            m = self.motion.setdefault(d.track_id, deque())
            m.append((now, *d.center, d.bbox[2] - d.bbox[0], d.height))
            while m and now - m[0][0] > DROP_WINDOW + 0.5:
                m.popleft()
            self.reported_lost.discard(d.track_id)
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
        for tid in [t for t, m in self.motion.items() if t not in live and (not m or now - m[-1][0] > 10)]:
            self.motion.pop(tid, None)
            self.full_seen.pop(tid, None)
            self.reported_lost.discard(tid)
        return events
