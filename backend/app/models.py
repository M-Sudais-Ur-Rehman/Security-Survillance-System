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


class Device(Base):
    """A camera / sensor node: a phone (pushes over the sensor WebSocket) or a pulled camera
    (USB webcam, RTSP/HTTP IP camera, video file) that the server opens itself."""
    __tablename__ = "devices"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    token: Mapped[str] = mapped_column(String(64), unique=True, index=True)  # pairing token in the sensor URL
    kind: Mapped[str] = mapped_column(String(16), default="phone")  # phone | usb | rtsp | http | file
    source: Mapped[str | None] = mapped_column(String(512), nullable=True)  # USB index, rtsp:// / http:// URL, file path
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    privacy_masks: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [[[x,y],...], ...] normalised polygons
    blur_faces: Mapped[str | None] = mapped_column(String(8), default="off")  # off | unknown | all
    last_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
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
    __tablename__ = "geofences"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    polygon: Mapped[list] = mapped_column(JSON)  # [[lat, lon], ...]
    mode: Mapped[str] = mapped_column(String(8), default="inside")  # alert when device is "inside" or "outside"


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
    motion_state: Mapped[str | None] = mapped_column(String(16), nullable=True)  # still | walking | running | fall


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
