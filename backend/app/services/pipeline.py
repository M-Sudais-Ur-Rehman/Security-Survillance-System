"""Per-device live processing.

The sensor WebSocket hands frames/IMU/GPS to DevicePipeline. Frames go into a 1-slot
"latest frame" mailbox (old frames are dropped, so a slow model never builds lag), and a
background task analyses at most PROCESS_FPS frames per second in a worker thread:

  frame -> PoseTracker (YOLO-pose + ByteTrack) -> LearnedActionRecognizer -> FaceRecognizer (every N frames per track)
        -> LearnedInteractionDetector + AnomalyDetector -> EventService (alerts, DB, clips) -> DashboardHub

Action and interaction events carry their keypoint window so operators can confirm/correct them
(training data). start_labeling() records labelled windows for the dashboard's recording tool.
"""
import asyncio
import base64
import logging
import time
from datetime import datetime, timezone

import cv2
import numpy as np
from sqlalchemy import select

from ..config import settings
from ..db import SessionLocal
from ..ml.anomaly import AnomalyDetector
from ..ml.face import get_face_recognizer
from ..ml.geofence import point_in_polygon
from ..ml.imu import IMUAnalyzer
from ..ml.learning.dataset import add_sample
from ..ml.learning.live import LearnedActionRecognizer, LearnedInteractionDetector
from ..ml.learning.windows import duration
from ..ml.pose_tracker import PoseTracker
from ..ml.types import DetectedEvent, Detection
from ..models import Device, Geofence, SensorSample
from .events import get_event_service
from .hub import hub
from .recorder import DeviceRecorder

log = logging.getLogger(__name__)
FACE_EVERY_N = 5
MIN_VISIBLE_KP = 7  # action events need a reasonably complete skeleton (not a head-and-shoulders crop)


def pose_ok(d: Detection) -> bool:
    if d.keypoints is None:
        return False
    vis = d.keypoints[:, 2] >= 0.4
    return int(vis.sum()) >= MIN_VISIBLE_KP and bool(vis[11] or vis[12])  # re-run face recognition on an unidentified track every N processed frames


class DevicePipeline:
    def __init__(self, device_id: int, name: str) -> None:
        self.device_id = device_id
        self.name = name
        self.pose = PoseTracker()
        self.actions = LearnedActionRecognizer(device_id)
        self.interactions = LearnedInteractionDetector(self.actions, device_id)
        self.anomalies = AnomalyDetector()
        self.imu = IMUAnalyzer()
        self.recorder = DeviceRecorder(device_id)
        self.faces = get_face_recognizer()
        self.identities: dict[int, tuple[int, str, float]] = {}
        self.face_counter: dict[int, int] = {}
        self.latest: tuple[bytes, float] | None = None
        self.frame_event = asyncio.Event()
        self.lat: float | None = None
        self.lon: float | None = None
        self.inside_fence: dict[int, bool] = {}
        self.last_sample = 0.0
        self.labeling: dict | None = None  # active labelled-clip recording (dashboard "Model training" page)
        self.task = asyncio.create_task(self._loop())

    # ---------- inputs from the phone ----------
    def on_frame(self, jpeg: bytes) -> None:
        self.latest = (jpeg, time.time())
        self.recorder.submit(jpeg)  # every frame goes to the recorder ring buffer / active clip
        self.frame_event.set()

    async def on_gps(self, msg: dict) -> None:
        self.lat, self.lon = msg["lat"], msg["lon"]
        await hub.broadcast({"type": "gps", "device_id": self.device_id, **msg}, self.device_id)
        events = []
        with SessionLocal() as db:
            dev = db.get(Device, self.device_id)
            dev.last_lat, dev.last_lon = self.lat, self.lon
            fences = list(db.scalars(select(Geofence)))
            db.commit()
        for f in fences:
            inside = point_in_polygon(self.lat, self.lon, f.polygon)
            was = self.inside_fence.get(f.id)
            self.inside_fence[f.id] = inside
            if was is not None and was != inside and inside == (f.mode == "inside"):
                events.append(DetectedEvent("geofence", "breach", 1.0, data={"geofence": f.name, "inside": inside}))
        if events:
            jpeg = self.latest[0] if self.latest else None
            await get_event_service().handle(self.device_id, events, jpeg, self.recorder, self.lat, self.lon)

    async def on_imu(self, msg: dict) -> None:
        events = self.imu.add(msg.get("samples", []))
        acc, gyro = self.imu.latest()
        await hub.broadcast({"type": "imu", "device_id": self.device_id, "acc": round(acc, 2),
                             "gyro": round(gyro, 1), "state": self.imu.state}, self.device_id)
        if events:
            jpeg = self.latest[0] if self.latest else None
            await get_event_service().handle(self.device_id, events, jpeg, self.recorder, self.lat, self.lon)
        now = time.time()
        if now - self.last_sample >= 1.0:  # 1 Hz history for map trail and charts
            self.last_sample = now
            with SessionLocal() as db:
                db.add(SensorSample(device_id=self.device_id, lat=self.lat, lon=self.lon,
                                    acc_mag=acc, gyro_mag=gyro, motion_state=self.imu.state))
                db.commit()

    # ---------- processing ----------
    async def _loop(self) -> None:
        period = 1.0 / settings.process_fps
        while True:
            await self.frame_event.wait()
            self.frame_event.clear()
            if not self.latest:
                continue
            jpeg, ts = self.latest
            t0 = time.time()
            try:
                dets, events, size = await asyncio.to_thread(self._analyze, jpeg)
            except Exception:
                log.exception("analysis failed on device %s", self.device_id)
                continue
            w, h = size
            await hub.broadcast({
                "type": "frame", "device_id": self.device_id, "ts": ts,
                "jpeg": base64.b64encode(jpeg).decode(), "width": w, "height": h,
                "detections": [d.to_msg(w, h) for d in dets],
                "recording": self.recorder.active,
                "labeling": self.labeling_status(),
                "models": {"action": self.actions.model_version, "interaction": self.interactions.version or 0},
                "latency_ms": round((time.time() - ts) * 1000),
            }, self.device_id)
            if events:
                await get_event_service().handle(self.device_id, events, jpeg, self.recorder, self.lat, self.lon)
            await asyncio.sleep(max(0.0, period - (time.time() - t0)))

    def _analyze(self, jpeg: bytes) -> tuple[list[Detection], list[DetectedEvent], tuple[int, int]]:
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        now = time.time()
        dets = self.pose(img)
        self.actions(dets, now)
        events: list[DetectedEvent] = []

        for d in dets:  # specific-person detection
            ident = self.identities.get(d.track_id)
            if ident is None and self.faces.available:
                n = self.face_counter.get(d.track_id, 0)
                self.face_counter[d.track_id] = n + 1
                if n % FACE_EVERY_N == 0:
                    ident = self.faces.identify(img, d.bbox)
                    if ident:
                        self.identities[d.track_id] = ident
                        events.append(DetectedEvent("person", "face_match", ident[2], d.track_id, ident[0],
                                                    {"name": ident[1]}))
            if ident:
                d.person_id, d.person_name, d.face_score = ident

        for d in dets:  # specific-action detection (rules decide which actions alert)
            if d.action not in ("standing", "walking", "unknown") and pose_ok(d) and \
                    (d.action_conf is None or d.action_conf >= settings.action_event_min_conf):
                events.append(DetectedEvent("action", d.action, d.action_conf or d.conf, d.track_id, d.person_id))
        events += self.interactions(dets, now)
        events += self.anomalies(dets, now, (w, h))
        for ev in events:  # keep the person's keypoint window so the label can be reviewed and learned from
            if ev.window is None and ev.track_id is not None and ev.category in ("action", "anomaly"):
                ev.window, ev.task = self.actions.window(ev.track_id), "action"
        self._label_step(dets, now)
        return dets, events, (w, h)

    # ---------- labelled clip recording (training data) ----------
    def start_labeling(self, task: str, label: str, seconds: float, delay: float, user_id: int | None) -> dict:
        now = time.time()
        self.labeling = {"task": task, "label": label, "start": now + delay, "end": now + delay + seconds,
                         "group": f"rec:{self.device_id}:{int(now)}", "count": 0, "last": 0.0, "user_id": user_id,
                         "done": False}
        return self.labeling_status()

    def labeling_status(self) -> dict | None:
        L = self.labeling
        if not L:
            return None
        now = time.time()
        state = "done" if L["done"] else "countdown" if now < L["start"] else "recording"
        return {"task": L["task"], "label": L["label"], "state": state, "count": L["count"],
                "remaining": round(max(0.0, (L["start"] if state == "countdown" else L["end"]) - now), 1)}

    def _label_step(self, dets: list[Detection], now: float) -> None:
        L = self.labeling
        if not L or L["done"] or now < L["start"]:
            return
        if now > L["end"]:
            L["done"] = True
            return
        if now - L["last"] < 0.5 or not dets:
            return
        people = sorted(dets, key=lambda d: d.height, reverse=True)  # the main subject(s) = largest in frame
        if L["task"] == "action":
            win = self.actions.window(people[0].track_id, since=L["start"])
        elif len(people) >= 2:
            win = self.actions.pair_window(people[0].track_id, people[1].track_id, since=L["start"])
        else:
            win = None
        if win is not None and duration(win) >= 1.0:
            add_sample(L["task"], win, L["label"], "recorded", L["group"], device_id=self.device_id, user_id=L["user_id"])
            L["count"] += 1
            L["last"] = now

    def close(self) -> None:
        self.task.cancel()
        self.recorder.stop()
        self.recorder.executor.shutdown(wait=False)  # queued writes + close still run


class PipelineManager:
    def __init__(self) -> None:
        self.pipelines: dict[int, DevicePipeline] = {}

    def get_or_create(self, device: Device) -> DevicePipeline:
        if device.id not in self.pipelines:
            self.pipelines[device.id] = DevicePipeline(device.id, device.name)
        return self.pipelines[device.id]

    def remove(self, device_id: int) -> None:
        p = self.pipelines.pop(device_id, None)
        if p:
            p.close()

    def online_ids(self) -> set[int]:
        return set(self.pipelines)


manager = PipelineManager()


def mark_seen(device_id: int) -> None:
    with SessionLocal() as db:
        dev = db.get(Device, device_id)
        if dev:
            dev.last_seen = datetime.now(timezone.utc)
            db.commit()
