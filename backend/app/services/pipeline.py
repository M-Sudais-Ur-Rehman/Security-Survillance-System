"""Per-device live processing.

The sensor WebSocket hands frames/IMU/GPS to DevicePipeline. Frames go into a 1-slot
"latest frame" mailbox (old frames are dropped, so a slow model never builds lag), and a
background task analyses at most PROCESS_FPS frames per second in a worker thread:

  frame -> PoseTracker (YOLO-pose + ByteTrack) -> ActionRecognizer -> FaceRecognizer (every N frames per track)
        -> InteractionDetector + AnomalyDetector -> EventService (alerts, DB, clips) -> DashboardHub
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
from ..ml.actions import ActionRecognizer
from ..ml.anomaly import AnomalyDetector
from ..ml.face import get_face_recognizer
from ..ml.interaction import InteractionDetector
from ..ml.pose_tracker import PoseTracker
from ..ml.types import DetectedEvent, Detection
from ..models import Device
from . import fusion as fusion_mod
from . import wearable as wearable_mod
from .events import get_event_service
from .fusion import fusion
from .hub import hub
from .recorder import DeviceRecorder
from .wearable import SensorNode

fusion_mod.MAX_CAMERA_DISTANCE_M = settings.fusion_max_camera_distance_m

log = logging.getLogger(__name__)
FACE_EVERY_N = 5  # re-run face recognition on an unidentified track every N processed frames


class DevicePipeline:
    def __init__(self, device_id: int, name: str) -> None:
        self.device_id = device_id
        self.name = name
        # camera models are created on the first frame, so wearable-only nodes never load YOLO
        self.pose: PoseTracker | None = None
        self.actions: ActionRecognizer | None = None
        self.interactions: InteractionDetector | None = None
        self.anomalies: AnomalyDetector | None = None
        self.recorder = DeviceRecorder(device_id)
        self.faces = get_face_recognizer()
        self.identities: dict[int, tuple[int, str, float]] = {}
        self.face_counter: dict[int, int] = {}
        self.latest: tuple[bytes, float] | None = None
        self.frame_event = asyncio.Event()
        self.sensors = SensorNode(device_id, name, self._emit)  # GPS + wearable IMU
        self.task = asyncio.create_task(self._loop())

    @property
    def lat(self) -> float | None:
        p = self.sensors.position()
        return p[0] if p else None

    @property
    def lon(self) -> float | None:
        p = self.sensors.position()
        return p[1] if p else None

    async def _emit(self, events: list[DetectedEvent], lat: float | None = None, lon: float | None = None) -> list[dict]:
        jpeg = self.latest[0] if self.latest else None
        return await get_event_service().handle(self.device_id, events, jpeg, self.recorder,
                                                lat if lat is not None else self.lat, lon if lon is not None else self.lon)

    def _ensure_camera(self) -> None:
        if self.pose is None:
            self.pose = PoseTracker()
            self.actions = ActionRecognizer()
            self.interactions = InteractionDetector()
            self.anomalies = AnomalyDetector()
            fusion.register_camera(self.device_id, self.sensors.position)

    # ---------- inputs from the phone ----------
    def on_frame(self, jpeg: bytes) -> None:
        self.latest = (jpeg, time.time())
        self.recorder.submit(jpeg)  # every frame goes to the recorder ring buffer / active clip
        self.frame_event.set()

    async def on_gps(self, msg: dict) -> None:
        await self.sensors.on_gps(msg)

    async def on_imu(self, msg: dict) -> None:
        await self.sensors.on_imu(msg)

    async def on_message(self, kind: str, msg: dict) -> None:
        """Other phone/wearable messages: hello, sos, fall_ok, label, battery."""
        if kind == "hello":
            await self.sensors.on_hello(msg)
        else:
            await self.sensors.on_message(kind, msg)

    def attach(self, send_json) -> None:
        """Give the pipeline a way to talk back to the phone / ESP32 (fall check, activity feedback)."""
        self.sensors.send_to_device = send_json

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
            fused, link_msgs = fusion.observe_camera(self.device_id, dets, events)
            events += fused
            for m in link_msgs:
                await hub.broadcast(m)
            await hub.broadcast({
                "type": "frame", "device_id": self.device_id, "ts": ts,
                "jpeg": base64.b64encode(jpeg).decode(), "width": w, "height": h,
                "detections": [d.to_msg(w, h) for d in dets],
                "recording": self.recorder.active,
                "latency_ms": round((time.time() - ts) * 1000),
            }, self.device_id)
            if events:
                await self._emit(events)
            await asyncio.sleep(max(0.0, period - (time.time() - t0)))

    def _analyze(self, jpeg: bytes) -> tuple[list[Detection], list[DetectedEvent], tuple[int, int]]:
        self._ensure_camera()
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
            if d.action not in ("standing", "walking", "unknown"):
                events.append(DetectedEvent("action", d.action, d.conf, d.track_id, d.person_id))
        events += self.interactions(dets, now)
        events += self.anomalies(dets, now)
        return dets, events, (w, h)

    def close(self) -> None:
        self.task.cancel()
        self.sensors.close()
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


async def _emit_for_device(device_id: int, events: list[DetectedEvent]) -> None:
    """Persist fused events on the device they belong to (camera snapshot + clip), or without one."""
    pipe = manager.pipelines.get(device_id)
    if pipe:
        await pipe._emit(events)
    else:
        await get_event_service().handle(device_id, events, None)


wearable_mod._emit_for_device_impl = _emit_for_device


def mark_seen(device_id: int) -> None:
    with SessionLocal() as db:
        dev = db.get(Device, device_id)
        if dev:
            dev.last_seen = datetime.now(timezone.utc)
            db.commit()
