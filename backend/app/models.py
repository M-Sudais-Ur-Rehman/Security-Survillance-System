"""Database schema. See docs/ARCHITECTURE.md section 6."""
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(128))
    role: Mapped[str] = mapped_column(String(16), default="operator")  # admin | operator | viewer
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


PUSHED_KINDS = ("phone", "esp32", "simulator")  # devices that connect to us over /ws/sensor
PULLED_KINDS = ("usb", "rtsp", "http", "file")    # cameras the server opens itself


def is_pulled(kind: str | None) -> bool:
    return (kind or "phone") in PULLED_KINDS


class Device(Base):
    """A camera / sensor node: a phone (camera and/or wearable, pushes over the sensor WebSocket),
    an ESP32 IMU/GPS wearable, or a pulled camera (USB webcam, RTSP/HTTP IP camera, video file)
    that the server opens itself."""
    __tablename__ = "devices"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    token: Mapped[str] = mapped_column(String(64), unique=True, index=True)  # pairing token in the sensor URL
    # pushed: phone | esp32 | simulator (connect over /ws/sensor);  pulled cameras: usb | rtsp | http | file
    kind: Mapped[str] = mapped_column(String(16), default="phone")
    source: Mapped[str | None] = mapped_column(String(512), nullable=True)  # USB index, rtsp:// / http:// URL, file path
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    privacy_masks: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [[[x,y],...], ...] normalised polygons
    blur_faces: Mapped[str | None] = mapped_column(String(8), default="off")  # off | unknown | all
    last_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    role: Mapped[str] = mapped_column(String(16), default="both")  # camera | wearable | both
    person_id: Mapped[int | None] = mapped_column(ForeignKey("persons.id", ondelete="SET NULL"), nullable=True)  # wearer
    route_id: Mapped[int | None] = mapped_column(ForeignKey("routes.id", ondelete="SET NULL"), nullable=True)  # patrol route
    battery: Mapped[float | None] = mapped_column(Float, nullable=True)  # 0..1
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Person(Base):
    """An enrolled person for face recognition (watchlist or known staff)."""
    __tablename__ = "persons"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(16), default="watchlist")  # watchlist | staff | vip
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    faces: Mapped[list["FaceEmbedding"]] = relationship(back_populates="person", cascade="all, delete-orphan")


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"
    id: Mapped[int] = mapped_column(primary_key=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("persons.id", ondelete="CASCADE"), index=True)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)  # float32[512] ArcFace or float32[128] SFace
    image_path: Mapped[str] = mapped_column(String(256))
    model: Mapped[str | None] = mapped_column(String(32), nullable=True)  # which face model produced it
    quality: Mapped[float | None] = mapped_column(Float, nullable=True)
    person: Mapped[Person] = relationship(back_populates="faces")


class AlertRule(Base):
    """What the operator wants to be alerted about (specific person / action / anomaly / zone)."""
    __tablename__ = "alert_rules"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(16))  # person | action | anomaly | interaction | geofence
    target: Mapped[str] = mapped_column(String(64), default="*")  # person id, action name, anomaly type, geofence id, or *
    device_id: Mapped[int | None] = mapped_column(ForeignKey("devices.id"), nullable=True)  # None = all devices
    severity: Mapped[str] = mapped_column(String(8), default="medium")  # low | medium | high | critical
    record_clip: Mapped[bool] = mapped_column(Boolean, default=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)


class Geofence(Base):
    """A zone: polygon [[lat, lon], ...] or circle (center + radius_m)."""
    __tablename__ = "geofences"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    polygon: Mapped[list] = mapped_column(JSON, default=list)  # [[lat, lon], ...]
    mode: Mapped[str] = mapped_column(String(8), default="inside")  # alert on "inside" (enter) | "outside" (exit) | "both"
    center: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [lat, lon] for circle zones
    radius_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    dwell_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)  # alert when inside longer than this
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)


class Route(Base):
    """Expected path for a patrol / escort wearable: leaving the corridor raises route_deviation."""
    __tablename__ = "routes"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    polyline: Mapped[list] = mapped_column(JSON)  # [[lat, lon], ...]
    corridor_m: Mapped[float] = mapped_column(Float, default=30.0)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)


class ImuRecording(Base):
    """Labelled wearable signal (canonical 50 Hz .npz) for training / fine-tuning the HAR model."""
    __tablename__ = "imu_recordings"
    id: Mapped[int] = mapped_column(primary_key=True)
    device_id: Mapped[int | None] = mapped_column(ForeignKey("devices.id", ondelete="SET NULL"), index=True, nullable=True)
    label: Mapped[str] = mapped_column(String(32), index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    seconds: Mapped[float] = mapped_column(Float, default=0.0)
    path: Mapped[str] = mapped_column(String(256))
    source: Mapped[str] = mapped_column(String(16), default="wearable")  # wearable | feedback | operator
    event_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)


class Event(Base):
    """Everything detected: person/action/anomaly/interaction/imu/geofence. Alerts are events with alert=True."""
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    device_id: Mapped[int | None] = mapped_column(ForeignKey("devices.id"), index=True, nullable=True)
    category: Mapped[str] = mapped_column(String(16), index=True)  # person | action | anomaly | interaction | imu | geofence | tamper | system
    type: Mapped[str] = mapped_column(String(32), index=True)  # e.g. face_match, fall, running, loitering, fight
    severity: Mapped[str] = mapped_column(String(8), default="low")
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    person_id: Mapped[int | None] = mapped_column(ForeignKey("persons.id"), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    data: Mapped[dict] = mapped_column(JSON, default=dict)
    snapshot_path: Mapped[str | None] = mapped_column(String(256), nullable=True)
    recording_id: Mapped[int | None] = mapped_column(ForeignKey("recordings.id"), nullable=True)
    alert: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    acknowledged_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Alert case workflow (operator triage): new -> acknowledged -> investigating -> resolved
    case_status: Mapped[str] = mapped_column(String(16), default="new")
    assigned_to: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    resolved_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    disposition: Mapped[str | None] = mapped_column(String(16), nullable=True)  # true_alarm | false_alarm | test | duplicate | other


class EventActivity(Base):
    """Case timeline of an alert: notes, assignment, escalation, acknowledge, resolve, reopen."""
    __tablename__ = "event_activity"
    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    username: Mapped[str | None] = mapped_column(String(64), nullable=True)
    kind: Mapped[str] = mapped_column(String(16))  # note | assign | escalate | ack | status | resolve | reopen
    text: Mapped[str] = mapped_column(Text, default="")
    data: Mapped[dict] = mapped_column(JSON, default=dict)


class Recording(Base):
    __tablename__ = "recordings"
    id: Mapped[int] = mapped_column(primary_key=True)
    device_id: Mapped[int] = mapped_column(ForeignKey("devices.id"), index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    path: Mapped[str] = mapped_column(String(256))
    trigger: Mapped[str] = mapped_column(String(16), default="manual")  # manual | event
    frames: Mapped[int] = mapped_column(Integer, default=0)


class SensorSample(Base):
    """Down-sampled GPS + IMU history (1 row/second/device) for the map trail and charts."""
    __tablename__ = "sensor_samples"
    id: Mapped[int] = mapped_column(primary_key=True)
    device_id: Mapped[int] = mapped_column(ForeignKey("devices.id"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    acc_mag: Mapped[float | None] = mapped_column(Float, nullable=True)  # |accelerationIncludingGravity| m/s^2
    gyro_mag: Mapped[float | None] = mapped_column(Float, nullable=True)  # |rotationRate| deg/s
    motion_state: Mapped[str | None] = mapped_column(String(16), nullable=True)  # HAR activity label
    speed: Mapped[float | None] = mapped_column(Float, nullable=True)  # m/s, Kalman-filtered GPS
    heading: Mapped[float | None] = mapped_column(Float, nullable=True)
    steps: Mapped[int | None] = mapped_column(Integer, nullable=True)



class ActionSample(Base):
    """One labelled pose-keypoint window for the learned action / interaction classifiers (see app/ml/learning/).

    The raw window (timestamps, keypoints, boxes) lives in an .npz file so features can change
    without re-collecting data. Samples come from operator feedback on events, the recording tool,
    imported videos, or (optionally) high-confidence pseudo-labels.
    """
    __tablename__ = "action_samples"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    task: Mapped[str] = mapped_column(String(16), default="action", index=True)  # action (1 person) | interaction (2 people)
    label: Mapped[str] = mapped_column(String(32), index=True)
    source: Mapped[str] = mapped_column(String(16), index=True)  # recorded | confirmed | corrected | imported | pseudo
    split: Mapped[str] = mapped_column(String(8), default="train", index=True)  # train | holdout
    group: Mapped[str] = mapped_column(String(64), index=True)  # recording session / event / video: never split across train+holdout
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    path: Mapped[str] = mapped_column(String(256))
    device_id: Mapped[int | None] = mapped_column(ForeignKey("devices.id"), nullable=True)
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id"), nullable=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)


class Identity(Base):
    """A persistent person identity ("G42"): every person the cameras see gets one, consistent across
    cameras and over time (app/ml/reid.py). Operators can name it, enrol it for face recognition,
    merge duplicates and split wrong links. Merged identities keep their row (status="merged",
    merged_into) so old events that mention them still resolve."""
    __tablename__ = "identities"
    id: Mapped[int] = mapped_column(primary_key=True)  # the number in "G42"
    name: Mapped[str | None] = mapped_column(String(64), nullable=True)  # operator label (no enrolment needed)
    notes: Mapped[str] = mapped_column(Text, default="")
    person_id: Mapped[int | None] = mapped_column(ForeignKey("persons.id", ondelete="SET NULL"), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(8), default="active", index=True)  # active | merged
    merged_into: Mapped[int | None] = mapped_column(Integer, nullable=True)
    first_seen: Mapped[float] = mapped_column(Float, default=0.0)
    last_seen: Mapped[float] = mapped_column(Float, default=0.0, index=True)
    face_sig: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)  # float32 mean face embedding
    body_sig: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    face_obs: Mapped[int] = mapped_column(Integer, default=0)
    best_face_quality: Mapped[float] = mapped_column(Float, default=0.0)
    thumb_path: Mapped[str | None] = mapped_column(String(256), nullable=True)
    devices: Mapped[list] = mapped_column(JSON, default=list)        # camera ids it was seen on
    wearable_ids: Mapped[list] = mapped_column(JSON, default=list)   # wearables fused with it
    cannot_link: Mapped[list] = mapped_column(JSON, default=list)    # ids an operator said are different people


class IdentitySighting(Base):
    """One continuous appearance of an identity on one camera (the person's journey)."""
    __tablename__ = "identity_sightings"
    id: Mapped[int] = mapped_column(primary_key=True)
    identity_id: Mapped[int] = mapped_column(Integer, index=True)
    device_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    device_name: Mapped[str] = mapped_column(String(64), default="")
    first: Mapped[float] = mapped_column(Float, index=True)
    last: Mapped[float] = mapped_column(Float)
    via: Mapped[str] = mapped_column(String(16), default="new")  # new | face | body | identity | split | merge
    face_sig: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)  # mean face embedding of this sighting
    thumb_path: Mapped[str | None] = mapped_column(String(256), nullable=True)


class IdentityConflict(Base):
    """Duplicate / inconsistent identity assignment for operator review: the same person under two ids,
    the same identity in two far-apart places at once, a duplicate enrolment, a cloned device ..."""
    __tablename__ = "identity_conflicts"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    # duplicate_id | auto_merged | simultaneous | impossible_travel | identity_clash | duplicate_enrollment
    # | device_clone | wearer_conflict
    kind: Mapped[str] = mapped_column(String(24), index=True)
    status: Mapped[str] = mapped_column(String(12), default="open", index=True)  # open | merged | distinct | dismissed
    identity_a: Mapped[int | None] = mapped_column(Integer, nullable=True)
    identity_b: Mapped[int | None] = mapped_column(Integer, nullable=True)
    person_a: Mapped[int | None] = mapped_column(Integer, nullable=True)
    person_b: Mapped[int | None] = mapped_column(Integer, nullable=True)
    device_a: Mapped[int | None] = mapped_column(Integer, nullable=True)
    device_b: Mapped[int | None] = mapped_column(Integer, nullable=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    severity: Mapped[str] = mapped_column(String(8), default="medium")
    data: Mapped[dict] = mapped_column(JSON, default=dict)
    resolved_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
