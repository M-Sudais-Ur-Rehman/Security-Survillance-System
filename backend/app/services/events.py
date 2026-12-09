"""Turns raw detector output into stored events and alerts.

1. de-duplicate (same event key within COOLDOWN seconds is dropped)
2. match against enabled AlertRules -> alert flag + severity, optional clip recording
3. save snapshot JPEG + Event row, broadcast to dashboards
"""
import time
from datetime import datetime, timezone

from sqlalchemy import select

from ..config import settings
from ..db import SessionLocal
from ..ml.learning.taxonomy import default_alerts
from ..ml.learning.windows import save_window
from ..ml.types import DetectedEvent
from ..models import AlertRule, Event
from .hub import hub

COOLDOWN = 20.0
SEVERITY_ORDER = ["low", "medium", "high", "critical"]

# Built-in defaults so the system is useful before any rules are configured
DEFAULT_ALERTS = {
    **default_alerts(),  # learned action / interaction classes (app/ml/learning/taxonomy.py)
    ("anomaly", "fall"): "critical",
    ("imu", "fall"): "critical",
    ("imu", "fall_no_recovery"): "critical",
    ("imu", "sos"): "critical",
    ("fusion", "fall_confirmed"): "critical",
    ("interaction", "fight"): "high",
    ("interaction", "fighting"): "high",
    ("interaction", "pushing"): "medium",
    ("action", "falling"): "critical",
    ("person", "face_match"): "high",
    ("geofence", "breach"): "high",
    ("tamper", "covered"): "high",
    ("tamper", "moved"): "high",
    ("tamper", "defocused"): "medium",
    ("geofence", "dwell"): "medium",
    ("gps", "route_deviation"): "medium",
    ("gps", "loitering"): "medium",
    ("gps", "speeding"): "medium",
    ("anomaly", "camera_moved"): "high",
    ("imu", "wearable_signal_lost"): "medium",
    # person identification / duplicate-id detection (app/ml/reid.py, app/services/identities.py)
    ("identity", "identity_clash"): "high",
    ("identity", "simultaneous_sighting"): "high",
    ("identity", "impossible_travel"): "high",
    ("identity", "wearable_mismatch"): "high",
    ("identity", "wearer_conflict"): "medium",
    ("identity", "device_clone"): "high",
}
# Events that must never be swallowed by the de-duplication cooldown
NO_COOLDOWN = {("imu", "sos")}


class EventService:
    def __init__(self) -> None:
        self.last_seen: dict[str, float] = {}
        self.rules: list[AlertRule] = []
        self.reload_rules()

    def reload_rules(self) -> None:
        with SessionLocal() as db:
            self.rules = list(db.scalars(select(AlertRule).where(AlertRule.enabled.is_(True))))

    def _match(self, ev: DetectedEvent, device_id: int) -> AlertRule | None:
        for r in self.rules:
            if r.device_id not in (None, device_id):
                continue
            kind_ok = r.kind == ev.category or (r.kind == "anomaly" and ev.category == "imu")
            if not kind_ok:
                continue
            if r.target in ("*", ev.type) or (ev.person_id is not None and r.target == str(ev.person_id)):
                return r
        return None

    async def handle(self, device_id: int, events: list[DetectedEvent], jpeg: bytes | None,
                     recorder=None, lat: float | None = None, lon: float | None = None) -> list[dict]:
        """Persist + broadcast events. Returns the broadcast payloads' "event" dicts (with ids)."""
        now = time.time()
        stored: list[dict] = []
        for ev in events:
            key = f"{device_id}:{ev.dedupe_key}"
            if now - self.last_seen.get(key, 0) < COOLDOWN and (ev.category, ev.type) not in NO_COOLDOWN:
                continue
            self.last_seen[key] = now

            rule = self._match(ev, device_id)
            severity = rule.severity if rule else DEFAULT_ALERTS.get((ev.category, ev.type), "low")
            is_alert = rule is not None or (ev.category, ev.type) in DEFAULT_ALERTS
            recording_id = None
            if is_alert and recorder is not None and (rule is None or rule.record_clip):
                recording_id = recorder.start("event")

            snapshot = None
            if jpeg:
                ts = datetime.now(timezone.utc)
                p = settings.snapshots_dir / str(device_id) / f"{ts:%Y%m%d_%H%M%S_%f}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(jpeg)
                snapshot = str(p)

            data = dict(ev.data)
            if ev.window is not None and ev.task:
                # keep the keypoint window so the operator can confirm / correct the label (feedback -> dataset)
                ts = datetime.now(timezone.utc)
                rel = f"{device_id}/{ts:%Y%m%d_%H%M%S_%f}_{ev.task}.npz"
                save_window(settings.action_windows_dir / rel, ev.window)
                data.update(task=ev.task, window_file=rel)

            with SessionLocal() as db:
                row = Event(device_id=device_id, category=ev.category, type=ev.type, severity=severity,
                            track_id=ev.track_id, person_id=ev.person_id, confidence=ev.confidence,
                            lat=lat, lon=lon, data=data, snapshot_path=snapshot,
                            recording_id=recording_id, alert=is_alert)
                db.add(row)
                db.commit()
                payload = {
                    "type": "alert" if is_alert else "event",
                    "event": {"id": row.id, "ts": row.ts.isoformat(), "device_id": device_id,
                              "category": ev.category, "event_type": ev.type, "severity": severity,
                              "track_id": ev.track_id, "person_id": ev.person_id,
                              "confidence": ev.confidence, "lat": lat, "lon": lon, "data": data,
                              "rule": rule.name if rule else None, "recording_id": recording_id},
                }
            payload["event"]["alert"] = is_alert
            stored.append(payload["event"])
            await hub.broadcast(payload, device_id)
            if is_alert:  # e-mail / Telegram / webhook per user settings
                from ..notify import dispatch
                dispatch(payload["event"], snapshot)
        return stored


event_service: EventService | None = None


def get_event_service() -> EventService:
    global event_service
    if event_service is None:
        event_service = EventService()
    return event_service
