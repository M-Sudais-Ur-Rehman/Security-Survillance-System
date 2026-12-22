"""Per-camera live processing.

Frames arrive from a phone (sensor WebSocket) or from a pulled source (USB / RTSP / HTTP / file,
see app/camera/sources.py) and go through DevicePipeline.on_frame():

  every frame  -> recorder ring buffer / active clip      (full frame rate, nothing dropped)
               -> live view to dashboards (<= LIVE_FPS)  (carries the newest detections)
               -> 1-slot "latest frame" mailbox           (older unanalysed frames are dropped,
                                                           so a slow model never builds lag)
  analysis loop (<= PROCESS_FPS, in a worker thread):
     decode -> quality metrics + low-light enhancement -> PoseTracker (YOLO11-pose + BoT-SORT)
     -> LearnedActionRecognizer -> FaceStage (whole-frame faces, quality gate, identity voting)
     -> LearnedInteractionDetector + AnomalyDetector -> frame hooks -> EventService -> DashboardHub

Action and interaction events carry their keypoint window so operators can confirm/correct them
(training data, docs/ACTION_LEARNING.md). start_labeling() records labelled windows for the
dashboard's "Model training" recording tool.
  health loop (1 Hz): camera_health broadcast, adaptive phone quality, stall detection.

Pipelines outlive short disconnects (STREAM_GRACE_SECONDS) so tracker state, identities and an
active recording survive a phone switching Wi-Fi or reloading the page.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2
import numpy as np
from sqlalchemy import select

from ..camera.adaptive import AdaptiveController
from concurrent.futures import ThreadPoolExecutor

from ..camera.enhance import LowLightEnhancer, measure
from ..camera.privacy import PrivacyFilter
from ..camera.sources import CaptureSource
from ..camera.stats import StreamStats
from ..camera.tamper import TamperDetector
from ..config import settings
from ..db import SessionLocal
from ..ml.actions import too_small
from ..ml.learning.taxonomy import QUIET_ACTIONS
from ..ml.types import DetectedEvent, Detection
from ..models import PULLED_KINDS, Device, is_pulled
from . import fusion as fusion_mod
from . import wearable as wearable_mod
from .events import get_event_service
from .fusion import fusion
from .hub import hub
from .recorder import DeviceRecorder
from .wearable import SensorNode

# DirectML (AMD/Intel on Windows) crashes the process (access violation / DmlFusedNode errors) when
# several threads create or run ONNX Runtime / torch-directml sessions at the same time. On DirectML
# all model work is therefore serialised; CUDA and CPU keep running cameras in parallel.
_dml_lock = threading.Lock()


def _dml_active() -> bool:
    if settings.inference_device.lower().startswith(("cpu", "cuda", "mps")):
        return False
    try:
        import onnxruntime as ort
        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def gpu_serial():
    return _dml_lock if _dml_active() else contextlib.nullcontext()

fusion_mod.MAX_CAMERA_DISTANCE_M = settings.fusion_max_camera_distance_m

MIN_VISIBLE_KP = 7  # action events need a reasonably complete skeleton (not a head-and-shoulders crop)


PRIVACY_MAX_PENDING = 2


def pose_ok(d: Detection) -> bool:
    if d.keypoints is None:
        return False
    vis = d.keypoints[:, 2] >= 0.4
    return int(vis.sum()) >= MIN_VISIBLE_KP and bool(vis[11] or vis[12])

log = logging.getLogger(__name__)

# Per-frame hooks: called after analysis with (device_id, detections, events, now). Other modules
# (e.g. sensor fusion) register here instead of editing the pipeline.
FrameHook = Callable[[int, list[Detection], list[DetectedEvent], float], None]
frame_hooks: list[FrameHook] = []

# Shared across cameras: limits concurrent model runs. asyncio.Semaphore wakes waiters in FIFO
# order, so cameras take turns fairly instead of all fighting for the same CPU cores at once.
_inference_slots: asyncio.Semaphore | None = None


def inference_slots() -> asyncio.Semaphore:
    global _inference_slots
    if _inference_slots is None:
        _inference_slots = asyncio.Semaphore(max(1, settings.inference_slots))
    return _inference_slots


@dataclass
class FrameItem:
    jpeg: bytes
    t_recv: float                 # server clock, s
    t_capture_ms: float | None    # phone clock, ms (phones) ; None for pulled sources
    seq: int | None = None
    img: np.ndarray | None = None  # already-decoded frame (pulled sources)
    claimed: bool = False


class DevicePipeline:
    def __init__(self, device_id: int, name: str, kind: str = "phone", privacy_masks: list | None = None,
                 blur_faces: str | None = "off") -> None:
        self.device_id = device_id
        self.privacy = PrivacyFilter(privacy_masks or [], blur_faces or "off")
        self._privacy_exec: ThreadPoolExecutor | None = None
        self._privacy_pending = 0
        self._handoff: tuple[bytes, np.ndarray] | None = None  # newest frame from a pulled source's reader thread
        self._handoff_scheduled = False
        self._handoff_lock = threading.Lock()
        self.name = name
        self.kind = kind
        target = settings.phone_max_fps if kind == "phone" else min(settings.live_fps, 15.0)
        self.stats = StreamStats(device_id, kind, target_fps=min(target, 8.0) if kind == "phone" else target)
        self.adaptive = AdaptiveController(max_fps=settings.phone_max_fps, max_width=settings.phone_max_width) \
            if kind == "phone" else None
        self.enhancer = LowLightEnhancer(settings.low_light_threshold, settings.low_light_threshold + 15,
                                         settings.low_light_enhance)
        # handheld phones move all the time: only covered/defocused are meaningful for them
        self.tamper = TamperDetector(check_moved=kind != "phone") if settings.tamper_detection else None
        self.recorder = DeviceRecorder(device_id)
        self.latest: FrameItem | None = None
        self.frame_event = asyncio.Event()
        self.last_dets: list[dict] = []
        self.pairs: dict[tuple[int, int], tuple[str, float]] = {}  # two tracks -> (latest interaction label, time)
        self.last_det_ts = 0.0
        self.next_live = 0.0
        self.conn = None                 # active phone WebSocket
        self.hello: dict = {}
        self._dark_ticks = 0            # last hello message from the phone (camera info, user agent)
        self.source: CaptureSource | None = None
        self.close_handle: asyncio.TimerHandle | None = None
        self.timings: dict[str, float] = {}
        self.labeling: dict | None = None  # active labelled-clip recording (dashboard "Model training" page)
        # ML components are created lazily on the first frame (wearable-only phones never load YOLO)
        self._ml_ready = False
        self._ml_loading: asyncio.Task | None = None
        self.pose = self.actions = self.interactions = self.anomalies = self.faces = None
        self.kp_filter = None
        self.blur_gate = None
        self.loop = asyncio.get_running_loop()
        self.sensors = SensorNode(device_id, name, self._emit)  # GPS + wearable IMU (docs/SENSORS.md)
        self.tasks = [asyncio.create_task(self._analysis_loop()), asyncio.create_task(self._health_loop())]

    # ---------- ML (lazy) ----------
    def _init_ml(self) -> None:
        with gpu_serial():
            self._init_ml_locked()

    def _init_ml_locked(self) -> None:
        from ..ml.anomaly import AnomalyDetector
        from ..ml.face_stage import FaceStage
        from ..ml.learning.live import LearnedActionRecognizer, LearnedInteractionDetector
        from ..ml.blur_gate import BlurGate
        from ..ml.keypoint_filter import KeypointFilter
        from ..ml.pose_tracker import PoseTracker
        self.pose = PoseTracker()
        self.kp_filter = KeypointFilter() if settings.keypoint_filter else None
        self.blur_gate = BlurGate() if settings.blur_gate else None
        self.actions = LearnedActionRecognizer(self.device_id)
        self.interactions = LearnedInteractionDetector(self.actions, self.device_id)
        self.anomalies = AnomalyDetector()
        self.faces = FaceStage()
        self._ml_ready = True
        self.loop.call_soon_threadsafe(fusion.register_camera, self.device_id, self.sensors.position)

    # ---------- position + event emission ----------
    @property
    def lat(self) -> float | None:
        p = self.sensors.position()
        return p[0] if p else None

    @property
    def lon(self) -> float | None:
        p = self.sensors.position()
        return p[1] if p else None

    async def _emit(self, events: list[DetectedEvent], lat: float | None = None, lon: float | None = None,
                    jpeg: bytes | None = None) -> list[dict]:
        if jpeg is None and self.latest is not None:
            jpeg = self.latest.jpeg
        return await get_event_service().handle(self.device_id, events, jpeg, self.recorder,
                                                lat if lat is not None else self.lat, lon if lon is not None else self.lon)

    # ---------- inputs ----------
    def on_frame(self, jpeg: bytes, t_capture_ms: float | None = None, seq: int | None = None,
                 img: np.ndarray | None = None) -> None:
        if self.privacy.active:
            # decode -> mask zones / pixelate faces -> re-encode off the event loop, in arrival order
            if self._privacy_exec is None:
                self._privacy_exec = ThreadPoolExecutor(1, thread_name_prefix=f"privacy{self.device_id}")
            # each waiting job holds a decoded frame (several MB): never let more than a couple queue up
            if self._privacy_pending >= PRIVACY_MAX_PENDING:
                self.stats.on_dropped()
                return
            self._privacy_pending += 1
            fut = self.loop.run_in_executor(self._privacy_exec, self._apply_privacy, jpeg, img)
            fut.add_done_callback(lambda f: self._accept_private(f, t_capture_ms, seq))
            return
        self._accept(jpeg, t_capture_ms, seq, img)

    def _apply_privacy(self, jpeg: bytes, img: np.ndarray | None) -> tuple[bytes, np.ndarray | None]:
        raw = img if img is not None else _decode(jpeg)
        if raw is None:
            return jpeg, img
        zoned = self.privacy.mask_zones(raw)
        boxes = self.privacy.faces_to_blur(self.last_dets)
        if not boxes and zoned is raw:
            return jpeg, raw
        out = PrivacyFilter.pixelate(zoned.copy(), boxes) if boxes else zoned
        return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), zoned

    def _accept_private(self, fut, t_capture_ms: float | None, seq: int | None) -> None:
        self._privacy_pending -= 1  # done callbacks run on the event loop, like on_frame
        try:
            jpeg, img = fut.result()
        except Exception:
            log.exception("privacy filter failed on device %s", self.device_id)
            self.stats.decode_errors += 1
            return
        self._accept(jpeg, t_capture_ms, seq, img)

    def set_privacy(self, masks: list, blur_faces: str) -> None:
        self.privacy.configure(masks, blur_faces)

    def _accept(self, jpeg: bytes, t_capture_ms: float | None, seq: int | None, img: np.ndarray | None) -> None:
        now = time.time()
        self.stats.on_frame(len(jpeg), t_capture_ms, now)
        if self.latest is not None and not self.latest.claimed:
            self.stats.on_dropped()  # previous frame was never analysed (model slower than camera)
        item = FrameItem(jpeg, now, t_capture_ms, seq, img)
        if img is not None:
            self.stats.height, self.stats.width = img.shape[:2]
        elif not self.stats.width:
            size = jpeg_size(jpeg)
            if size:
                self.stats.width, self.stats.height = size
        self.latest = item
        self.recorder.submit(jpeg)
        if now >= self.next_live:
            self.next_live = now + 1.0 / max(settings.live_fps, 1.0)
            self._publish_frame(item, self.last_dets, live=True)
        self.frame_event.set()

    def on_frame_threadsafe(self, img: np.ndarray, jpeg: bytes, t_capture: float) -> None:
        """Called by CaptureSource reader threads.

        Newest frame wins: the reader thread parks the frame in a slot and wakes the event loop only when no
        wake-up is already waiting. Scheduling one callback per frame let decoded frames (a few MB each) pile up
        in the loop's queue whenever the loop was busy, which grew the server by gigabytes in minutes."""
        with self._handoff_lock:
            self._handoff = (jpeg, img)
            if self._handoff_scheduled:
                return
            self._handoff_scheduled = True
        self.loop.call_soon_threadsafe(self._take_handoff)

    def _take_handoff(self) -> None:
        with self._handoff_lock:
            item, self._handoff = self._handoff, None
            self._handoff_scheduled = False
        if item is not None:
            self.on_frame(item[0], None, None, item[1])

    def on_source_status(self, status: str, error: str | None) -> None:
        def apply() -> None:
            if status == "connected":
                self.stats.on_connect()
            else:
                self.stats.on_disconnect(error)
            hub.publish({"type": "device_status", "device_id": self.device_id, "name": self.name,
                         "online": status == "connected", "error": error})
        self.loop.call_soon_threadsafe(apply)

    def _publish_frame(self, item: FrameItem, dets: list[dict], live: bool) -> None:
        if not hub.clients:
            return
        h, w = self.stats.height, self.stats.width
        hub.publish_frame({
            "device_id": self.device_id, "ts": item.t_recv, "seq": item.seq, "width": w, "height": h,
            "detections": dets, "pairs": self._live_pairs(), "det_age_ms": round((time.time() - self.last_det_ts) * 1000) if live and self.last_det_ts else 0,
            "recording": self.recorder.active,
            "labeling": self.labeling_status(),
            "models": self.model_versions(),
            "latency_ms": round(self.stats.latency_ms or 0),
            "fps": round(self.stats.fps_proc or self.stats.fps_in or 0, 1),
        }, item.jpeg, self.device_id)

    PAIR_HOLD_S = 2.5  # an interaction stays drawn on the live tile this long after it was last detected

    def _note_pairs(self, events: list) -> None:
        now = time.time()
        for ev in events:
            tracks = (ev.data or {}).get("tracks") if ev.category == "interaction" else None
            if tracks and len(tracks) == 2:
                self.pairs[tuple(sorted(tracks))] = (ev.type, now)
        for k in [k for k, (_, t) in self.pairs.items() if now - t > self.PAIR_HOLD_S]:
            del self.pairs[k]

    def _live_pairs(self) -> list[dict]:
        now = time.time()
        return [{"a": a, "b": b, "label": lab} for (a, b), (lab, t) in self.pairs.items() if now - t <= self.PAIR_HOLD_S]

    async def on_gps(self, msg: dict) -> None:
        await self.sensors.on_gps(msg)  # Kalman filter, geofences, routes, loitering (app/ml/gps.py)

    async def on_imu(self, msg: dict) -> None:
        await self.sensors.on_imu(msg)  # HAR, fall detection, fusion with cameras

    async def on_message(self, kind: str, msg: dict) -> None:
        """Other phone/wearable messages: hello, sos, fall_ok, label, battery, visibility."""
        if kind == "hello":
            await self.sensors.on_hello(msg)
        else:
            await self.sensors.on_message(kind, msg)

    def attach(self, send_json) -> None:
        """Give the wearable logic a way to talk back to the phone / ESP32 (fall check, activity feedback)."""
        self.sensors.send_to_device = send_json

    # ---------- processing ----------
    async def _analysis_loop(self) -> None:
        period = 1.0 / max(settings.process_fps, 0.1)
        while True:
            await self.frame_event.wait()
            self.frame_event.clear()
            item = self.latest
            if item is None or item.claimed:
                continue
            item.claimed = True  # claimed for analysis (a newer frame replacing it counts as a drop)
            if not self._ml_ready and settings.ml_enabled:
                if self._ml_loading is None:
                    self._ml_loading = asyncio.create_task(asyncio.to_thread(self._init_ml))
                if not self._ml_loading.done():
                    await self._update_size_only(item)
                    continue
                if self._ml_loading.exception():
                    log.error("ML init failed on device %s: %s", self.device_id, self._ml_loading.exception())
                    self._ml_loading = None
                    await asyncio.sleep(5)
                    continue
            async with inference_slots():
                item = self.latest if self.latest is not None else item  # take the newest frame after waiting
                item.claimed = True
                t0 = time.time()
                try:
                    dets, events, size = await asyncio.to_thread(self._analyze, item)
                except Exception:
                    log.exception("analysis failed on device %s", self.device_id)
                    self.stats.decode_errors += 1
                    dets = None
            if dets is None:
                await asyncio.sleep(0.2)
                continue
            infer = time.time() - t0
            w, h = size
            fused, link_msgs = fusion.observe_camera(self.device_id, dets, events)  # camera <-> wearable links
            events += fused
            for m in link_msgs:
                await hub.broadcast(m)
            self.stats.on_processed(infer, item.t_recv, item.t_capture_ms)
            self.last_dets = [d.to_msg(w, h) for d in dets]
            self._note_pairs(events)
            self.last_det_ts = time.time()
            if self.latest is item:  # nothing newer arrived: show this frame with its exact detections
                self._publish_frame(item, self.last_dets, live=False)
            if settings.debug_dump_dir:
                try:
                    from . import debug_dump
                    debug_dump.dump(self.device_id, dets, events, item.jpeg, time.time())
                except Exception:
                    log.exception("debug dump failed")
            for hook in frame_hooks:
                try:
                    hook(self.device_id, dets, events, time.time())
                except Exception:
                    log.exception("frame hook failed")
            if events:
                await self._emit(events, jpeg=item.jpeg)
            await asyncio.sleep(max(0.0, period - (time.time() - t0)))

    async def _update_size_only(self, item: FrameItem) -> None:
        img = item.img if item.img is not None else await asyncio.to_thread(_decode, item.jpeg)
        if img is not None:
            self.stats.height, self.stats.width = img.shape[:2]

    def _analyze(self, item: FrameItem) -> tuple[list[Detection], list[DetectedEvent], tuple[int, int]]:
        with gpu_serial():
            return self._analyze_locked(item)

    def _analyze_locked(self, item: FrameItem) -> tuple[list[Detection], list[DetectedEvent], tuple[int, int]]:
        img = item.img if item.img is not None else _decode(item.jpeg)
        if img is None:
            raise ValueError("undecodable JPEG")
        h, w = img.shape[:2]
        self.stats.height, self.stats.width = h, w
        now = time.time()
        brightness, sharpness = measure(img)
        det_img, enhanced = self.enhancer(img, brightness)
        self.stats.on_quality(brightness, sharpness, self.enhancer.active, enhanced)
        events: list[DetectedEvent] = []
        if self.tamper is not None:
            events += self.tamper.update(img, now)
            self.stats.tamper = self.tamper.state
        if not settings.ml_enabled or self.pose is None:
            return [], events, (w, h)
        t = time.time()
        dets = self.pose(det_img)
        if self.kp_filter is not None:
            self.kp_filter(dets, now)  # smoothing + short gap filling before anything reads keypoints
        if self.blur_gate is not None:
            self.blur_gate(det_img, dets)  # marks motion-blurred people; their frames don't drive actions
        self.timings["pose_ms"] = (time.time() - t) * 1000
        getattr(self.actions, "rules", self.actions).frame_size = (w, h)
        self.actions(dets, now)
        face_only, face_events = self.faces(det_img, dets, now)
        self.timings.update(self.faces.timings)
        events += face_events

        for d in dets:  # specific-action detection (rules decide which actions alert)
            if d.action not in QUIET_ACTIONS and pose_ok(d) and \
                    (d.action_conf is None or d.action_conf >= settings.event_min_conf(d.action)):
                events.append(DetectedEvent("action", d.action, d.action_conf or d.conf, d.track_id, d.person_id))
        # boxes too small to be judged (a ceiling fan, a speck far away) are still drawn, but raise no
        # interaction, anomaly (fall, loitering) or person number
        people = [d for d in dets if not too_small(d, (w, h))]
        events += self.interactions(people, now)
        events += self.anomalies(people, now, (w, h))
        for ev in events:  # keep the person's keypoint window so the label can be reviewed and learned from
            if ev.window is None and ev.track_id is not None and ev.category in ("action", "anomaly"):
                ev.window, ev.task = self.actions.window(ev.track_id), "action"
        self._label_step(dets, now)
        if settings.reid_enabled:
            from ..ml.reid import get_reid
            t = time.time()
            events += get_reid().observe(self.device_id, self.name, people + face_only, det_img, now)
            self.timings["reid_ms"] = (time.time() - t) * 1000
        return dets + face_only, events, (w, h)

    # ---------- learned models ----------
    def model_versions(self) -> dict | None:
        if self.actions is None:
            return None
        return {"action": self.actions.model_version, "interaction": self.interactions.version or 0}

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
        from ..ml.learning.dataset import add_sample
        from ..ml.learning.windows import duration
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

    # ---------- health / adaptation ----------
    async def _health_loop(self) -> None:
        tick = 0
        while True:
            await asyncio.sleep(1.0)
            tick += 1
            if self.source is None and getattr(self.sensors, "role", "both") == "wearable":
                continue  # a wearable sends no video: no camera health (it would always read "stalled")
            snap = self.stats.snapshot()
            snap["timings_ms"] = {k: round(v) for k, v in self.timings.items()}
            snap["name"] = self.name
            snap["recording"] = self.recorder.active
            if self.adaptive:
                snap["stream_config"] = self.adaptive.cfg.to_msg()
            hub.publish(snap, self.device_id)
            # dark scene on a phone that has a flashlight: ask it to turn the torch on (once per
            # dark episode; never off automatically, the torch itself makes the scene bright)
            if self.kind == "phone" and self.conn is not None and settings.auto_torch:
                if self.stats.low_light:
                    self._dark_ticks += 1
                    if self._dark_ticks == 5 and (self.hello.get("camera") or {}).get("torch"):
                        await self.send_phone({"type": "torch", "on": True, "reason": "low_light"})
                else:
                    self._dark_ticks = 0
            if self.adaptive and self.conn is not None and tick % int(AdaptiveController.ADJUST_EVERY) == 0:
                msg = self.adaptive.update(net_latency_ms=self.stats._net.value, rtt_ms=self.stats.rtt_ms,
                                           fps_in=self.stats.fps_in, fps_proc=self.stats.fps_proc,
                                           inflight_lag=self.phone_lag, infer_ms=self.stats.infer_ms)
                if msg:
                    self.stats.target_fps = msg["fps"]
                    await self.send_phone(msg)

    phone_lag: float = 0.0  # fraction of time the phone was blocked on flow control (from its ping stats)

    async def send_phone(self, msg: dict) -> None:
        ws = self.conn
        if ws is None:
            return
        try:
            await ws.send_json(msg)
        except Exception:
            pass

    # ---------- lifecycle ----------
    def start_source(self, source: str, kind: str) -> None:
        self.source = CaptureSource(source, self.on_frame_threadsafe, self.on_source_status, kind=kind,
                                    max_fps=min(settings.live_fps, 15.0), max_width=settings.capture_max_width,
                                    name=f"{self.device_id}:{self.name}")
        self.source.start()

    def close(self) -> None:
        for t in self.tasks:
            t.cancel()
        self.sensors.close()
        if self.source:
            self.source.stop()
        self.recorder.stop()
        self.recorder.executor.shutdown(wait=False)  # queued writes + close still run
        if self._privacy_exec:
            self._privacy_exec.shutdown(wait=False)


def jpeg_size(jpeg: bytes) -> tuple[int, int] | None:
    """(width, height) from the JPEG SOF header without decoding."""
    i, n = 2, len(jpeg)
    while i + 9 < n:
        if jpeg[i] != 0xFF:
            i += 1
            continue
        marker = jpeg[i + 1]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h = int.from_bytes(jpeg[i + 5:i + 7], "big")
            w = int.from_bytes(jpeg[i + 7:i + 9], "big")
            return w, h
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        i += 2 + int.from_bytes(jpeg[i + 2:i + 4], "big")
    return None


def _decode(jpeg: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


class PipelineManager:
    def __init__(self) -> None:
        self.pipelines: dict[int, DevicePipeline] = {}

    def get_or_create(self, device: Device) -> DevicePipeline:
        p = self.pipelines.get(device.id)
        if p is None:
            kind = getattr(device, "kind", None) or "phone"
            p = DevicePipeline(device.id, device.name, kind if is_pulled(kind) else "phone",
                               getattr(device, "privacy_masks", None), getattr(device, "blur_faces", None))
            self.pipelines[device.id] = p
        if p.close_handle:  # reconnected within the grace period
            p.close_handle.cancel()
            p.close_handle = None
        return p

    def release(self, device_id: int, grace: float | None = None) -> None:
        """Phone disconnected: keep the pipeline for `grace` seconds in case it comes back."""
        p = self.pipelines.get(device_id)
        if not p:
            return
        grace = settings.stream_grace_seconds if grace is None else grace
        if p.close_handle:
            p.close_handle.cancel()
        p.close_handle = asyncio.get_running_loop().call_later(grace, self.remove, device_id)

    def remove(self, device_id: int) -> None:
        p = self.pipelines.pop(device_id, None)
        if p:
            if p.close_handle:
                p.close_handle.cancel()
            p.close()

    def online_ids(self) -> set[int]:
        return {i for i, p in self.pipelines.items() if p.stats.connected}

    def health(self) -> list[dict]:
        return [p.stats.snapshot() | {"name": p.name, "timings_ms": {k: round(v) for k, v in p.timings.items()}}
                for p in self.pipelines.values()]

    async def start_pulled_sources(self) -> int:
        """Open every enabled USB / RTSP / HTTP / file camera from the database."""
        with SessionLocal() as db:
            devices = list(db.scalars(select(Device).where(Device.kind.in_(PULLED_KINDS), Device.enabled.is_(True))))
        for d in devices:
            self.start_pulled(d)
        return len(devices)

    def start_pulled(self, device: Device) -> DevicePipeline | None:
        if not device.source:
            return None
        self.remove(device.id)
        p = self.get_or_create(device)
        p.start_source(device.source, device.kind)
        return p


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
