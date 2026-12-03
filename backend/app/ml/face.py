"""Specific-person detection: face detection (YuNet) + face embedding (SFace), both ONNX models
that ship with OpenCV's FaceDetectorYN / FaceRecognizerSF, so no dlib build is needed on Windows.
Download the models with `python scripts/download_models.py`.
"""
import logging
import threading

import cv2
import numpy as np

from ..config import settings

log = logging.getLogger(__name__)

YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"


class FaceRecognizer:
    def __init__(self) -> None:
        self.detector = None
        self.recognizer = None
        self._lock = threading.Lock()
        self.gallery: list[tuple[int, str, np.ndarray]] = []  # (person_id, name, normalised embedding)
        det_path, rec_path = settings.models_dir / YUNET, settings.models_dir / SFACE
        if not (det_path.exists() and rec_path.exists()):
            log.warning("Face models missing in %s: run scripts/download_models.py", settings.models_dir)
            return
        self.detector = cv2.FaceDetectorYN.create(str(det_path), "", (320, 320), 0.8)
        self.recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")

    @property
    def available(self) -> bool:
        return self.detector is not None

    def detect(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        with self._lock:
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(img)
        return faces if faces is not None else np.empty((0, 15))

    def embed(self, img: np.ndarray, face: np.ndarray) -> np.ndarray:
        with self._lock:
            aligned = self.recognizer.alignCrop(img, face)
            feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9)

    def embed_largest(self, img: np.ndarray) -> np.ndarray | None:
        """For enrollment: embedding of the biggest face in a photo."""
        if not self.available:
            return None
        faces = self.detect(img)
        if len(faces) == 0:
            return None
        face = max(faces, key=lambda f: f[2] * f[3])
        return self.embed(img, face)

    def set_gallery(self, gallery: list[tuple[int, str, np.ndarray]]) -> None:
        self.gallery = gallery

    def identify(self, frame: np.ndarray, bbox) -> tuple[int, str, float] | None:
        """Look for a face in the upper part of a person box and match it against the gallery."""
        if not self.available or not self.gallery:
            return None
        x1, y1, x2, y2 = map(int, bbox)
        y2 = y1 + int((y2 - y1) * 0.5)  # head/upper body only
        crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
        if crop.size == 0 or crop.shape[0] < 40 or crop.shape[1] < 30:
            return None
        faces = self.detect(crop)
        if len(faces) == 0:
            return None
        emb = self.embed(crop, max(faces, key=lambda f: f[2] * f[3]))
        best = max(((pid, name, float(np.dot(emb, g))) for pid, name, g in self.gallery), key=lambda t: t[2])
        return best if best[2] >= settings.face_match_threshold else None


_instance: FaceRecognizer | None = None


def get_face_recognizer() -> FaceRecognizer:
    global _instance
    if _instance is None:
        _instance = FaceRecognizer()
    return _instance
