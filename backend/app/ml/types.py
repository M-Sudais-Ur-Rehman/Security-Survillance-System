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
        }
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
