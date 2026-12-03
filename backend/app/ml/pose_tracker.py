"""Person detection + multi-person pose + tracking in one pass using YOLO11-pose and ByteTrack.

We use YOLO-pose rather than MediaPipe because it handles many people per frame and gives
stable track IDs, which the action / interaction / anomaly modules need. One instance per
device so each camera keeps its own tracker state.
"""
import logging

import numpy as np

from ..config import settings
from .types import Detection

log = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
except ImportError:  # ML extras not installed
    YOLO = None


class PoseTracker:
    def __init__(self) -> None:
        self.model = None
        if YOLO is None or not settings.ml_enabled:
            log.warning("ultralytics not available or ML disabled: person detection is off")
            return
        weights = settings.models_dir / settings.pose_model
        self.model = YOLO(str(weights) if weights.exists() else settings.pose_model)

    @property
    def available(self) -> bool:
        return self.model is not None

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        if self.model is None:
            return []
        res = self.model.track(frame, persist=True, classes=[0], conf=0.4, tracker="bytetrack.yaml", verbose=False)[0]
        if res.boxes is None or res.boxes.id is None:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        ids = res.boxes.id.int().cpu().tolist()
        confs = res.boxes.conf.cpu().numpy()
        kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else [None] * len(ids)
        return [Detection(track_id=i, bbox=tuple(map(float, b)), conf=float(c), keypoints=k)
                for i, b, c, k in zip(ids, boxes, confs, kps)]
