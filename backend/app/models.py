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
    """A sensor node: a phone (camera and/or wearable) or an ESP32 IMU/GPS wearable."""
    __tablename__ = "devices"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    token: Mapped[str] = mapped_column(String(64), unique=True, index=True)  # pairing token in the sensor URL
    last_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    role: Mapped[str] = mapped_column(String(16), default="both")  # camera | wearable | both
    kind: Mapped[str] = mapped_column(String(16), default="phone")  # phone | esp32 | simulator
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
    embedding: Mapped[bytes] = mapped_column(LargeBinary)  # float32[128] from SFace
    image_path: Mapped[str] = mapped_column(String(256))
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
    category: Mapped[str] = mapped_column(String(16), index=True)  # person | action | anomaly | interaction | imu | geofence | system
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
    motion_state: Mapped[str | None] = mapped_column(String(16), nullable=True)  # HAR activity label
    speed: Mapped[float | None] = mapped_column(Float, nullable=True)  # m/s, Kalman-filtered GPS
    heading: Mapped[float | None] = mapped_column(Float, nullable=True)
    steps: Mapped[int | None] = mapped_column(Integer, nullable=True)
