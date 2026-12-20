"""Per-device GPS + wearable IMU handling (the non-camera half of a DevicePipeline).

Owns the GpsAnalyzer and WearableAnalyzer for one device, maps the device clock to server time,
registers the device with the fusion engine, runs the wearer-facing flows (fall "I'm OK" check,
SOS, labelled data recording) and persists the 1 Hz sensor history.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from datetime import datetime, timezone
from typing import Awaitable, Callable

import numpy as np
from sqlalchemy import select

from ..config import settings
from ..db import SessionLocal
from ..ml.gps import GpsAnalyzer, GpsConfig, Route as RouteCfg, Zone
from ..ml.har import load_har_backend
from ..ml.imu import WearableAnalyzer
from ..ml.imu_signal import LABELS
from ..ml.types import DetectedEvent
from ..models import PULLED_KINDS, PUSHED_KINDS, Device, Geofence, ImuRecording, Person, Route, SensorSample
from .fusion import WearableInfo, fusion
from .hub import hub

log = logging.getLogger(__name__)
ROLES = {"camera", "wearable", "both"}
IMU_LOSS_S = 15.0
DATA_LABELS = set(LABELS) | {"other"}

_config_version = 0


def bump_config() -> None:
    """Call after geofences / routes / device sensor settings change so nodes reload at once."""
    global _config_version
    _config_version += 1


def gps_config() -> GpsConfig:
    return GpsConfig(max_accuracy_m=settings.gps_max_accuracy_m, loiter_radius_m=settings.gps_loiter_radius_m,
                     loiter_seconds=settings.gps_loiter_seconds, speed_limit_mps=settings.gps_speed_limit_mps,
                     gps_lost_seconds=settings.gps_lost_seconds)


EmitFn = Callable[[list[DetectedEvent], float | None, float | None], Awaitable[list[dict]]]


class SensorNode:
    def __init__(self, device_id: int, name: str, emit: EmitFn) -> None:
        self.device_id = device_id
        self.name = name
        self.emit = emit  # persists events with this device's snapshot / recorder
        self.send_to_device: Callable[[dict], Awaitable[None]] | None = None
        self.role = "both"
        self.kind = "phone"
        self.person_id: int | None = None
        self.person_name: str | None = None
        self.route_id: int | None = None
        self.battery: float | None = None
        self.gps = GpsAnalyzer(gps_config())
        self.imu = WearableAnalyzer(load_har_backend(settings.models_dir, settings.ml_device), self.role)
        self.offsets: deque[float] = deque(maxlen=100)  # server_recv - device_t (s)
        self.last_imu_rx = 0.0
        self.last_gps_rx = 0.0
        self.last_sample = 0.0
        self.last_broadcast = 0.0
        self.seen_version = -1
        self.last_reload = 0.0
        self.label: tuple[str, float] | None = None  # (label, device start t) while recording
        self.fall_checks: dict[int, float] = {}  # event id -> deadline
        self.visibility = "visible"
        self.signal_lost = False
        self.sensor_errors: dict[str, str] = {}
        self._load_device()
        self._register_fusion()
        self.task = asyncio.create_task(self._loop())

    # ---------- configuration ----------
    def _load_device(self) -> None:
        with SessionLocal() as db:
            dev = db.get(Device, self.device_id)
            if not dev:
                return
            self.kind = dev.kind or "phone"
            # USB / RTSP / file cameras carry no IMU: never treat them as wearables
            self.role = "camera" if self.kind in PULLED_KINDS else (dev.role or "both")
            self.person_id = dev.person_id
            self.route_id = dev.route_id
            self.battery = dev.battery
            self.person_name = db.get(Person, dev.person_id).name if dev.person_id and db.get(Person, dev.person_id) else None
            zones = [Zone(g.id, g.name, g.polygon or None, g.center, g.radius_m, g.mode, g.dwell_seconds)
                     for g in db.scalars(select(Geofence)) if g.enabled is not False]
            route = db.get(Route, dev.route_id) if dev.route_id else None
        self.imu.role = self.role
        self.gps.set_zones(zones)
        self.gps.set_route(RouteCfg(route.id, route.name, route.polyline, route.corridor_m)
                           if route and route.enabled and route.polyline else None)
        self.seen_version = _config_version
        self.last_reload = time.time()

    def _register_fusion(self) -> None:
        if self.role in ("wearable", "both"):
            fusion.register_wearable(WearableInfo(
                self.device_id, self.name, self.person_id, self.person_name,
                motion=lambda since: [(t + self.offset, e) for t, e in self.imu.motion_energy(since - self.offset)],
                position=self.position, activity=lambda: self.imu.tracker.label))
        else:
            fusion.wearables.pop(self.device_id, None)

    def set_role(self, role: str | None, kind: str | None = None) -> None:
        changed = False
        if role in ROLES and role != self.role:
            self.role, changed = role, True
            self.imu.role = role
        if kind in PUSHED_KINDS and kind != self.kind:
            self.kind, changed = kind[:16], True
        if changed:
            with SessionLocal() as db:
                dev = db.get(Device, self.device_id)
                if dev:
                    dev.role, dev.kind = self.role, self.kind
                    db.commit()
            self._register_fusion()

    @property
    def offset(self) -> float:
        return min(self.offsets) if self.offsets else 0.0

    def position(self) -> tuple[float, float] | None:
        st = self.gps.state
        return (st.lat, st.lon) if st else None

    # ---------- inputs ----------
    async def on_hello(self, msg: dict) -> None:
        self.set_role(msg.get("role"), msg.get("kind"))
        self.imu.set_units(msg.get("acc_unit"), msg.get("gyro_unit"))

    async def on_gps(self, msg: dict) -> None:
        now = time.time()
        self.last_gps_rx = now
        st, events = self.gps.add_fix(msg, now)
        if st is None:
            return
        await hub.broadcast({"type": "gps", "device_id": self.device_id, **st.to_msg()}, self.device_id)
        with SessionLocal() as db:
            dev = db.get(Device, self.device_id)
            if dev:
                dev.last_lat, dev.last_lon = st.lat, st.lon
                db.commit()
        if events:
            await self.emit(events, st.lat, st.lon)

    async def on_imu(self, msg: dict) -> None:
        samples = msg.get("samples") or []
        if not samples:
            return
        now = time.time()
        self.last_imu_rx = now
        try:
            self.offsets.append(now - float(samples[-1]["t"]) / 1000.0)
        except (KeyError, TypeError, ValueError):
            pass
        if self.signal_lost:
            self.signal_lost = False
            await hub.broadcast({"type": "wearable_status", "device_id": self.device_id, "imu_live": True,
                                 "visibility": self.visibility}, self.device_id)
        events = self.imu.add(samples)
        if events:
            await self._handle_imu_events(events)
        self._update_still_hint(now)
        # ~5 Hz to dashboards, paced on the device clock so replayed / bursty batches still stream
        dev_t = self.imu.last_t
        if dev_t is not None and abs(dev_t - self.last_broadcast) >= 0.2:
            self.last_broadcast = dev_t
            await hub.broadcast(self.imu_message(), self.device_id)

    def _update_still_hint(self, now: float) -> None:
        """Tell the GPS filter when the wearer is not moving (indoor drift suppression)."""
        if self.role == "camera":
            self.gps.set_still(True, now)  # a fixed camera never moves
            return
        energy = [e for _, e in list(self.imu.motion_series)[-6:]]
        still = (self.imu.tracker.label in ("standing", "sitting", "lying") and len(energy) >= 4
                 and max(energy) < 0.05)
        self.gps.set_still(still, now)

    async def on_message(self, kind: str, msg: dict) -> None:
        if kind == "visibility":
            # the phone page went to the background / screen locked: browsers pause motion sensors
            self.visibility = "hidden" if msg.get("state") == "hidden" else "visible"
            await hub.broadcast({"type": "wearable_status", "device_id": self.device_id, "visibility": self.visibility,
                                 "imu_live": time.time() - self.last_imu_rx < 3}, self.device_id)
            return
        if kind == "sensor_error":
            sensor, error = str(msg.get("sensor", "unknown"))[:16], str(msg.get("error") or "")[:200]
            if error:
                self.sensor_errors[sensor] = error
            else:  # the sensor recovered (e.g. GPS lock after approximate network fixes)
                self.sensor_errors.pop(sensor, None)
            await hub.broadcast({"type": "wearable_status", "device_id": self.device_id,
                                 "errors": self.sensor_errors}, self.device_id)
            return
        if kind == "sos":
            lat, lon = self.position() or (None, None)
            await self.emit([DetectedEvent("imu", "sos", 1.0, person_id=self.person_id,
                                           data={"wearer": self.person_name or self.name, "source": msg.get("source", "button")})],
                            lat, lon)
        elif kind == "fall_ok":
            await self._fall_ok(msg.get("event_id"))
        elif kind == "label":
            await self._label(msg.get("label"))
        elif kind == "battery":
            try:
                self.battery = max(0.0, min(1.0, float(msg.get("level"))))
            except (TypeError, ValueError):
                return
            with SessionLocal() as db:
                dev = db.get(Device, self.device_id)
                if dev:
                    dev.battery = self.battery
                    db.commit()

    # ---------- flows ----------
    async def _handle_imu_events(self, events: list[DetectedEvent]) -> None:
        lat, lon = self.position() or (None, None)
        for ev in events:
            if self.person_id is not None and ev.person_id is None:
                ev.person_id = self.person_id
            ev.data.setdefault("wearer", self.person_name or self.name)
        stored = await self.emit(events, lat, lon)
        for row in stored:
            if row["category"] == "imu" and row["event_type"] == "fall":
                deadline = time.time() + settings.fall_check_seconds
                self.fall_checks[row["id"]] = deadline
                if self.imu.fall_open is not None:
                    self.imu.fall_open["event_id"] = row["id"]
                await self._send({"type": "fall_check", "event_id": row["id"], "seconds": settings.fall_check_seconds})
                await hub.broadcast({"type": "fall_check", "device_id": self.device_id, "event_id": row["id"],
                                     "deadline_ts": deadline}, self.device_id)
        fused = fusion.observe_wearable_events(self.device_id, events, self.offset)
        for cam_id, fev in fused:
            await _emit_for_device(cam_id, [fev])

    async def _fall_ok(self, event_id) -> None:
        f = self.imu.fall_acknowledged(True)
        eid = event_id if isinstance(event_id, int) else (f or {}).get("event_id")
        self.fall_checks.pop(eid, None)
        lat, lon = self.position() or (None, None)
        await self.emit([DetectedEvent("imu", "fall_cancelled", 1.0, person_id=self.person_id,
                                       data={"fall_event_id": eid, "wearer": self.person_name or self.name})], lat, lon)
        await hub.broadcast({"type": "fall_check_result", "device_id": self.device_id, "event_id": eid, "ok": True},
                            self.device_id)

    async def _label(self, label: str | None) -> None:
        """Start (label) / stop (null) recording labelled training data from this wearable."""
        last_t = self.imu.last_t
        if label:
            if label not in DATA_LABELS:
                await self._send({"type": "label_ack", "ok": False, "error": f"unknown label {label}"})
                return
            self.label = (label, last_t if last_t is not None else 0.0)
            await self._send({"type": "label_ack", "ok": True, "recording": label})
            return
        if not self.label or last_t is None:
            return
        name, start = self.label
        self.label = None
        rec = save_recording(self.device_id, self.imu, name, start, last_t, "wearable")
        await self._send({"type": "label_ack", "ok": rec is not None, "saved": name,
                          "seconds": round(rec.seconds, 1) if rec else 0})

    async def _send(self, msg: dict) -> None:
        if self.send_to_device:
            try:
                await self.send_to_device(msg)
            except Exception:  # device gone; nothing to do
                log.debug("send to device %s failed", self.device_id)

    # ---------- periodic ----------
    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            try:
                await self._tick()
            except Exception:
                log.exception("sensor tick failed for device %s", self.device_id)

    async def _tick(self) -> None:
        now = time.time()
        if self.seen_version != _config_version or now - self.last_reload > 15:
            self._load_device()
        events = self.gps.tick(now) if self.last_gps_rx else []
        # wearable went quiet while a fall is open: still escalate on schedule
        if self.imu.fall_open and now - self.last_imu_rx > 5:
            events += self.imu._post_fall(self.imu.last_t + (now - self.last_imu_rx) if self.imu.last_t else now)
        # the wearable stopped streaming motion while still connected (app backgrounded, screen locked,
        # permission revoked): a fall would go unnoticed, so tell the operators
        if (self.role != "camera" and self.last_imu_rx and not self.signal_lost
                and now - self.last_imu_rx > IMU_LOSS_S):
            self.signal_lost = True
            reason = "app in background or screen locked" if self.visibility == "hidden" else "no motion data"
            events.append(DetectedEvent("imu", "wearable_signal_lost", 0.9, person_id=self.person_id, data={
                "seconds": round(now - self.last_imu_rx), "reason": reason, "wearer": self.person_name or self.name,
                "fall_open": bool(self.imu.fall_open)}))
            await hub.broadcast({"type": "wearable_status", "device_id": self.device_id, "imu_live": False,
                                 "visibility": self.visibility, "reason": reason}, self.device_id)
        if events:
            lat, lon = self.position() or (None, None)
            await self.emit(events, lat, lon)
        for eid, deadline in list(self.fall_checks.items()):
            if now > deadline:
                self.fall_checks.pop(eid)
                await hub.broadcast({"type": "fall_check_result", "device_id": self.device_id, "event_id": eid,
                                     "ok": False}, self.device_id)
        for cam_id, fev in fusion.tick(now):
            await _emit_for_device(cam_id, [fev])
        if now - self.last_sample >= 1.0 and (self.last_imu_rx > now - 2 or self.last_gps_rx > now - 2):
            self.last_sample = now
            snap = self.imu.snapshot() if self.imu.n else None
            st = self.gps.state
            with SessionLocal() as db:
                db.add(SensorSample(device_id=self.device_id, lat=st.lat if st else None, lon=st.lon if st else None,
                                    accuracy=st.accuracy if st else None, speed=st.speed if st else None,
                                    heading=st.heading if st else None, acc_mag=snap.acc if snap else None,
                                    gyro_mag=snap.gyro if snap else None, motion_state=snap.activity if snap else None,
                                    steps=snap.steps if snap else None))
                db.commit()
            if self.last_imu_rx > now - 2 and snap and self.role != "camera":
                await self._send({"type": "activity", "activity": snap.activity, "conf": snap.activity_conf,
                                  "steps": snap.steps, "posture": snap.posture})

    # ---------- outputs ----------
    def imu_message(self) -> dict:
        s = self.imu.snapshot()
        link = fusion.links.get(self.device_id)
        msg = {"type": "imu", "device_id": self.device_id, "acc": s.acc, "gyro": s.gyro, "state": s.activity,
               "activity": s.activity, "activity_conf": s.activity_conf, "probs": s.probs, "posture": s.posture,
               "steps": s.steps, "cadence_spm": s.cadence_spm, "battery": self.battery, "model": s.model, "role": self.role,
               "recording_label": self.label[0] if self.label else None, **s.raw}
        if link:
            msg["linked"] = {"camera_id": link.camera_id, "track_id": link.track_id, "method": link.method}
        return msg

    def state(self) -> dict:
        st = self.gps.state
        return {"device_id": self.device_id, "name": self.name, "role": self.role, "kind": self.kind,
                "person_id": self.person_id, "person_name": self.person_name, "route_id": self.route_id,
                "battery": self.battery, "imu_live": time.time() - self.last_imu_rx < 3,
                "gps_live": time.time() - self.last_gps_rx < 10,
                "gps": st.to_msg() if st else None, "odometer_m": round(self.gps.odometer_m, 1),
                "imu": self.imu_message() if self.imu.n else None,
                "fall_open": bool(self.imu.fall_open and not self.imu.fall_open.get("ok")),
                "visibility": self.visibility, "signal_lost": self.signal_lost, "sensor_errors": self.sensor_errors,
                "clock_offset_s": round(self.offset, 3)}

    def close(self) -> None:
        self.task.cancel()
        for msg in fusion.unregister(self.device_id):
            asyncio.get_event_loop().create_task(hub.broadcast(msg))


def save_recording(device_id: int, analyzer: WearableAnalyzer, label: str, start_t: float, end_t: float, source: str,
                   event_id: int | None = None, user_id: int | None = None) -> ImuRecording | None:
    """Write the canonical 50 Hz signal between two device-clock times to the dataset folder."""
    data = analyzer.export(start_t, end_t)
    if data is None:
        return None
    ts = datetime.now(timezone.utc)
    folder = settings.imu_dataset_dir / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"dev{device_id}_{ts:%Y%m%d_%H%M%S_%f}.npz"
    np.savez_compressed(path, label=np.array(label), **data)
    seconds = float(data["t"][-1] - data["t"][0])
    with SessionLocal() as db:
        rec = ImuRecording(device_id=device_id, label=label, seconds=seconds, path=str(path), source=source,
                           event_id=event_id, created_by=user_id)
        db.add(rec)
        db.commit()
    log.info("saved %.1fs of '%s' IMU data from device %s -> %s", seconds, label, device_id, path)
    return rec


# set by services.pipeline to persist fused events with the right device's snapshot / recorder
_emit_for_device_impl: Callable[[int, list[DetectedEvent]], Awaitable[None]] | None = None


async def _emit_for_device(device_id: int, events: list[DetectedEvent]) -> None:
    if _emit_for_device_impl:
        await _emit_for_device_impl(device_id, events)
