from dataclasses import dataclass, field

import numpy as np

# COCO-17 keypoint indices used by YOLO pose
NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 0, 5, 6, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16


@dataclass
class Detection:
    track_id: int
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    conf: float
    keypoints: np.ndarray | None = None  # (17, 3) x, y, visibility
    action: str = "unknown"
    action_conf: float | None = None  # probability from the learned model (None = rule-based)
    action_stable: int = 0  # processed frames the shown action has been held (after hysteresis)
    person_id: int | None = None
    person_name: str | None = None
    face_score: float | None = None
    source: str = "body"  # body = YOLO person box | face = face-only track (close-up, body out of frame)
    face_bbox: tuple[float, float, float, float] | None = None
    face_quality: float | None = None
    face_embedding: np.ndarray | None = None  # ArcFace embedding of this frame's face (not sent to clients)
    global_id: str | None = None              # cross-camera identity, e.g. "G12" (app/ml/reid.py)
    identity_name: str | None = None          # operator label of that identity (not face-enrolled)
    wearable_id: int | None = None  # set by the fusion engine when a wearable is linked to this track
    wearer_name: str | None = None
    rule_action: str | None = None   # what the geometry rules said (diagnostics; the shown label is `action`)
    model_action: str | None = None  # what the learned model said before the geometry check
    blurred: bool = False            # this frame's crop is much blurrier than usual for the track (blur_gate.py)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    def to_msg(self, w: int, h: int) -> dict:
        """Normalised (0-1) coordinates for the dashboard overlay."""
        x1, y1, x2, y2 = self.bbox
        msg = {
            "track_id": self.track_id,
            "bbox": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
            "conf": round(self.conf, 3),
            "action": self.action,
            "action_conf": None if self.action_conf is None else round(self.action_conf, 2),
            "person_id": self.person_id,
            "person_name": self.person_name,
            "source": self.source,
            "global_id": self.global_id,
        }
        if self.identity_name:
            msg["identity_name"] = self.identity_name
        if self.face_score is not None:
            msg["face_score"] = round(self.face_score, 3)
        if self.face_bbox is not None:
            fx1, fy1, fx2, fy2 = self.face_bbox
            msg["face_bbox"] = [round(fx1 / w, 4), round(fy1 / h, 4), round(fx2 / w, 4), round(fy2 / h, 4)]
            msg["face_quality"] = None if self.face_quality is None else round(self.face_quality, 2)
        if self.wearable_id is not None:
            msg["wearable_id"], msg["wearer_name"] = self.wearable_id, self.wearer_name
        if self.keypoints is not None:
            msg["keypoints"] = [[round(float(x) / w, 4), round(float(y) / h, 4), round(float(v), 2)] for x, y, v in self.keypoints]
        return msg


@dataclass
class DetectedEvent:
    """Raw event produced by a detector, before rule matching / persistence."""
    category: str  # person | action | anomaly | interaction | imu | geofence
    type: str
    confidence: float = 1.0
    track_id: int | None = None
    person_id: int | None = None
    data: dict = field(default_factory=dict)
    # keypoint window (learning/windows.py) kept with the event so an operator can confirm/correct it
    window: dict | None = field(default=None, repr=False)
    task: str | None = None  # "action" | "interaction": which label set the window belongs to

    @property
    def dedupe_key(self) -> str:
        return f"{self.category}:{self.type}:{self.track_id}:{self.person_id}"
