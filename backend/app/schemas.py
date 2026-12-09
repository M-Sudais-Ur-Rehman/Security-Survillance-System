"""Pydantic request/response models for the REST API."""
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: "UserOut"


class UserOut(ORM):
    id: int
    username: str
    role: str
    is_active: bool


class UserCreate(BaseModel):
    username: str
    password: str
    role: str = "operator"


class UserUpdate(BaseModel):
    role: str | None = None
    is_active: bool | None = None
    password: str | None = None


class PasswordChange(BaseModel):
    current_password: str
    new_password: str


class DeviceCreate(BaseModel):
    name: str
    kind: str = "phone"          # phone | usb | rtsp | http | file
    source: str | None = None    # USB index, rtsp:// or http:// URL, or video file path (not for phones)
    enabled: bool = True


class DeviceUpdate(BaseModel):
    name: str | None = None
    source: str | None = None
    enabled: bool | None = None


class SourceTest(BaseModel):
    source: str
    kind: str | None = None


class PrivacyIn(BaseModel):
    masks: list[list[list[float]]] = []   # polygons of normalised [x, y] points
    blur_faces: str = "off"               # off | unknown | all


class StreamConfigIn(BaseModel):
    auto: bool = False
    fps: float | None = None
    width: int | None = None
    quality: float | None = None


class DeviceOut(ORM):
    id: int
    name: str
    token: str
    kind: str | None = "phone"
    source: str | None = None    # credentials redacted
    enabled: bool | None = True
    last_seen: datetime | None
    last_lat: float | None
    last_lon: float | None
    role: str | None = "both"
    kind: str | None = "phone"
    person_id: int | None = None
    route_id: int | None = None
    battery: float | None = None
    online: bool = False
    state: str = "offline"       # ok | degraded | stalled | offline (camera health)
    privacy_masks: list | None = None
    blur_faces: str | None = "off"


class DeviceSensorConfig(BaseModel):
    """PATCH body: any field left out is unchanged; send null to clear person_id / route_id."""
    name: str | None = None
    role: str | None = None  # camera | wearable | both
    kind: str | None = None  # phone | esp32 | simulator
    person_id: int | None = None
    route_id: int | None = None


class RouteIn(BaseModel):
    name: str
    polyline: list[list[float]]
    corridor_m: float = 30.0
    enabled: bool = True


class RouteOut(ORM, RouteIn):
    id: int


class LabelIn(BaseModel):
    """Label a time window of a wearable's recent signal (epoch seconds, server clock)."""
    label: str
    start: float
    end: float


class FeedbackIn(BaseModel):
    """Operator verdict on an IMU / fusion event, saved as training data for the HAR model."""
    correct: bool
    label: str | None = None  # true activity when the event was wrong (e.g. "sitting")


class FusionLinkIn(BaseModel):
    wearable_id: int
    camera_id: int | None = None  # null camera/track = remove the manual link
    track_id: int | None = None


class ImuRecordingOut(ORM):
    id: int
    device_id: int | None
    label: str
    started_at: datetime
    seconds: float
    source: str
    event_id: int | None


class PersonOut(ORM):
    id: int
    name: str
    category: str
    notes: str
    face_count: int = 0


class AlertRuleIn(BaseModel):
    name: str
    kind: str
    target: str = "*"
    device_id: int | None = None
    severity: str = "medium"
    record_clip: bool = True
    enabled: bool = True


class AlertRulePatch(BaseModel):
    name: str | None = None
    target: str | None = None
    device_id: int | None = None
    severity: str | None = None
    record_clip: bool | None = None
    enabled: bool | None = None


class AlertRuleOut(ORM, AlertRuleIn):
    id: int


class GeofenceIn(BaseModel):
    name: str
    polygon: list[list[float]] = []
    mode: str = "inside"  # inside (alert on enter) | outside (alert on exit) | both
    center: list[float] | None = None  # circle zone: [lat, lon] + radius_m
    radius_m: float | None = None
    dwell_seconds: float | None = None
    enabled: bool = True


class GeofenceOut(ORM, GeofenceIn):
    id: int


class EventOut(ORM):
    id: int
    ts: datetime
    device_id: int | None
    category: str
    type: str
    severity: str
    track_id: int | None
    person_id: int | None
    confidence: float | None
    lat: float | None
    lon: float | None
    data: dict
    snapshot_path: str | None
    recording_id: int | None
    alert: bool
    acknowledged_at: datetime | None
    acknowledged_by: int | None = None
    case_status: str | None = "new"
    assigned_to: int | None = None
    resolved_at: datetime | None = None
    disposition: str | None = None


class RecordingOut(ORM):
    id: int
    device_id: int
    started_at: datetime
    ended_at: datetime | None
    trigger: str
    frames: int
