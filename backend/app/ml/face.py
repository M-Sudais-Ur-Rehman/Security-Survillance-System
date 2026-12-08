"""Specific-person detection: face detection + quality gating + embedding + gallery matching.

Two interchangeable backends (FACE_BACKEND=auto|arcface|sface):

* arcface (default when the models are present): InsightFace SCRFD detector + ArcFace (w600k)
  embeddings, run directly with ONNX Runtime (no insightface/cython build needed on Windows).
  Uses CUDA / DirectML / CPU execution providers, whichever is installed.
  FACE_PACK=buffalo_l (SCRFD-10G + ResNet-50, most accurate, best on GPU) or
  buffalo_s (SCRFD-500M + MobileFaceNet, ~10x faster, good on CPU). auto = l on GPU, s on CPU.
* sface: OpenCV YuNet + SFace (ships with OpenCV, smallest and fastest, less accurate).

Download the models with `python scripts/download_models.py`.
Note: the InsightFace model packs are released for non-commercial research use; for a commercial
deployment swap in a licensed model of the same shape (any 112x112 -> 512-d ArcFace ONNX works).

Reliability features
* Faces are detected on the *whole frame* (not just inside YOLO person boxes), so close-up faces
  whose body is out of frame are still found (pipeline turns them into face-only tracks).
* Quality gate before matching: detector score, face size, sharpness, exposure and head yaw.
  Low-quality faces are never matched, which removes most false identifications.
* Temporal voting per track (IdentityVoter): an identity is confirmed only after consistent
  matches over several frames (or one very strong match), with a margin over the runner-up.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import settings

log = logging.getLogger(__name__)

try:
    import onnxruntime as ort
except ImportError:  # optional
    ort = None

YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
PACKS = {"buffalo_l": ("det_10g.onnx", "w600k_r50.onnx"), "buffalo_s": ("det_500m.onnx", "w600k_mbf.onnx")}

# 5-point template for 112x112 ArcFace alignment (left eye, right eye, nose, left mouth, right mouth)
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def onnx_providers() -> list[str]:
    """Best available ONNX Runtime providers, honouring INFERENCE_DEVICE (auto|cpu|cuda|dml)."""
    if ort is None:
        return []
    avail = ort.get_available_providers()
    want = settings.inference_device.lower()
    order = {"cpu": ["CPUExecutionProvider"],
             "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
             "dml": ["DmlExecutionProvider", "CPUExecutionProvider"]}.get(
        want, ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"])
    return [p for p in order if p in avail] or ["CPUExecutionProvider"]


@dataclass
class FaceObs:
    """One detected face. bbox = x1,y1,x2,y2 in frame pixels; kps = 5x2 landmarks (image left eye first)."""
    bbox: tuple[float, float, float, float]
    kps: np.ndarray
    score: float
    raw: np.ndarray | None = None  # backend-specific row (YuNet) for alignment
    quality: float = 0.0
    quality_ok: bool = False
    reject: str | None = None
    yaw: float = 0.0
    sharpness: float = 0.0
    embedding: np.ndarray | None = None

    @property
    def size(self) -> float:
        return min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1])

    @property
    def center(self) -> tuple[float, float]:
        return (self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2


def align_112(img: np.ndarray, kps: np.ndarray) -> np.ndarray:
    m, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
    if m is None:
        m = cv2.getAffineTransform(kps[:3].astype(np.float32), ARCFACE_DST[:3])
    return cv2.warpAffine(img, m, (112, 112), borderValue=0)


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.4) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thr)[0] + 1]
    return keep


class ArcFaceBackend:
    def __init__(self, pack: str, det_size: int = 640) -> None:
        det_file, rec_file = PACKS[pack]
        folder = settings.models_dir / pack
        providers = onnx_providers()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.det = ort.InferenceSession(str(folder / det_file), opts, providers=providers)
        self.rec = ort.InferenceSession(str(folder / rec_file), opts, providers=providers)
        self.det_in = self.det.get_inputs()[0].name
        self.det_out = [o.name for o in self.det.get_outputs()]
        self.rec_in = self.rec.get_inputs()[0].name
        self.det_size = det_size
        self.name = f"arcface_{pack}"
        self.dim = 512
        self.default_threshold = 0.40 if pack == "buffalo_l" else 0.38
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}
        log.info("Face backend %s on %s", self.name, self.det.get_providers()[0])

    def detect(self, img: np.ndarray, thresh: float = 0.5) -> list[FaceObs]:
        h, w = img.shape[:2]
        size = self.det_size
        scale = size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.det.run(self.det_out, {self.det_in: blob})
        scores_l, boxes_l, kps_l = [], [], []
        for idx, stride in enumerate((8, 16, 32)):
            scores = outs[idx].reshape(-1)
            bbox = outs[idx + 3].reshape(-1, 4) * stride
            kps = outs[idx + 6].reshape(-1, 10) * stride
            gh, gw = size // stride, size // stride
            key = (gh, gw, stride)
            if key not in self._anchor_cache:
                centers = np.stack(np.mgrid[:gh, :gw][::-1], axis=-1).astype(np.float32).reshape(-1, 2) * stride
                self._anchor_cache[key] = np.repeat(centers, 2, axis=0)  # 2 anchors per location
            centers = self._anchor_cache[key]
            pos = np.where(scores >= thresh)[0]
            if pos.size == 0:
                continue
            c = centers[pos]
            b = np.stack([c[:, 0] - bbox[pos, 0], c[:, 1] - bbox[pos, 1],
                          c[:, 0] + bbox[pos, 2], c[:, 1] + bbox[pos, 3]], axis=-1)
            k = kps[pos].reshape(-1, 5, 2) + c[:, None, :]
            scores_l.append(scores[pos]); boxes_l.append(b); kps_l.append(k)
        if not scores_l:
            return []
        scores = np.concatenate(scores_l)
        boxes = np.concatenate(boxes_l) / scale
        kpss = np.concatenate(kps_l) / scale
        keep = _nms(boxes, scores)
        out = []
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            out.append(FaceObs((max(0.0, float(x1)), max(0.0, float(y1)), min(float(w), float(x2)), min(float(h), float(y2))),
                               kpss[i].astype(np.float32), float(scores[i])))
        return out

    def aligned(self, img: np.ndarray, face: FaceObs) -> np.ndarray:
        return align_112(img, face.kps)

    def embed(self, img: np.ndarray, face: FaceObs, aligned: np.ndarray | None = None) -> np.ndarray:
        crop = aligned if aligned is not None else self.aligned(img, face)
        # flip-augmented embedding (more robust). One image per run: DirectML (AMD RX 6600) fails on
        # this model with a batch of 2 ("BatchNormalization ... The parameter is incorrect").
        feat = np.zeros(self.dim, np.float32)
        for im in (crop, cv2.flip(crop, 1)):
            blob = cv2.dnn.blobFromImage(im, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            feat += self.rec.run(None, {self.rec_in: blob})[0][0].astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9)


class SFaceBackend:
    def __init__(self) -> None:
        self.detector = cv2.FaceDetectorYN.create(str(settings.models_dir / YUNET), "", (320, 320), 0.6)
        self.recognizer = cv2.FaceRecognizerSF.create(str(settings.models_dir / SFACE), "")
        self.name = "sface"
        self.dim = 128
        self.default_threshold = 0.363

    def detect(self, img: np.ndarray, thresh: float = 0.6) -> list[FaceObs]:
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        self.detector.setScoreThreshold(thresh)
        _, faces = self.detector.detect(img)
        out = []
        for f in faces if faces is not None else []:
            x, y, fw, fh = f[:4]
            kps = f[4:14].reshape(5, 2)
            kps = kps[[1, 0, 2, 4, 3]]  # YuNet: right eye, left eye, nose, right mouth, left mouth -> image-left first
            out.append(FaceObs((max(0.0, float(x)), max(0.0, float(y)), min(float(w), float(x + fw)), min(float(h), float(y + fh))),
                               kps.astype(np.float32), float(f[14]), raw=f))
        return out

    def aligned(self, img: np.ndarray, face: FaceObs) -> np.ndarray:
        return self.recognizer.alignCrop(img, face.raw)

    def embed(self, img: np.ndarray, face: FaceObs, aligned: np.ndarray | None = None) -> np.ndarray:
        crop = aligned if aligned is not None else self.aligned(img, face)
        feat = self.recognizer.feature(crop).flatten().astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9)


def estimate_yaw(kps: np.ndarray) -> float:
    """Rough |yaw| in degrees from 5 landmarks: nose offset from the eye midpoint relative to eye distance."""
    le, re, nose = kps[0], kps[1], kps[2]
    eye_dist = float(np.linalg.norm(re - le)) + 1e-6
    mid = (le + re) / 2
    # project nose offset onto the eye axis
    axis = (re - le) / eye_dist
    off = float(np.dot(nose - mid, axis)) / eye_dist  # ~0 frontal, ~0.5 near profile
    return float(np.degrees(np.arcsin(np.clip(off * 2, -1, 1))))


def assess_quality(face: FaceObs, aligned: np.ndarray, min_px: int, min_sharp: float,
                   max_yaw: float, min_score: float) -> None:
    """Fills face.quality (0..1), quality_ok and reject reason."""
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    face.sharpness = float(cv2.Laplacian(gray[16:100, 16:96], cv2.CV_64F).var())
    bright = float(gray[16:100, 16:96].mean())
    face.yaw = estimate_yaw(face.kps)
    checks = [
        ("low_score", face.score >= min_score, min(1.0, face.score)),
        ("too_small", face.size >= min_px, min(1.0, face.size / (2 * min_px))),
        ("blurry", face.sharpness >= min_sharp, min(1.0, face.sharpness / (3 * min_sharp))),
        ("bad_exposure", 35 <= bright <= 225, 1.0 - abs(bright - 128) / 128),
        ("profile", abs(face.yaw) <= max_yaw, 1.0 - abs(face.yaw) / 90),
    ]
    face.reject = next((name for name, ok, _ in checks if not ok), None)
    face.quality_ok = face.reject is None
    face.quality = float(np.prod([max(0.05, q) for _, _, q in checks]) ** (1 / len(checks)))


class FaceRecognizer:
    def __init__(self) -> None:
        self.backend = None
        self._lock = threading.Lock()
        self.gallery_ids: list[tuple[int, str]] = []
        self.gallery: np.ndarray = np.empty((0, 1), dtype=np.float32)
        self._load_backend()

    def _load_backend(self) -> None:
        choice = settings.face_backend.lower()
        pack = settings.face_pack
        if pack == "auto":
            gpu = any(p in onnx_providers() for p in ("CUDAExecutionProvider", "DmlExecutionProvider"))
            pack = "buffalo_l" if gpu else "buffalo_s"
            if not all((settings.models_dir / pack / f).exists() for f in PACKS[pack]):
                pack = "buffalo_s" if pack == "buffalo_l" else "buffalo_l"
        have_arc = ort is not None and all((settings.models_dir / pack / f).exists() for f in PACKS[pack])
        have_sface = (settings.models_dir / YUNET).exists() and (settings.models_dir / SFACE).exists()
        try:
            if choice in ("auto", "arcface") and have_arc:
                self.backend = ArcFaceBackend(pack, settings.face_det_size)
            elif choice in ("auto", "sface") and have_sface:
                self.backend = SFaceBackend()
        except Exception:
            log.exception("could not load face backend")
            self.backend = None
        if self.backend is None:
            log.warning("Face models missing in %s: run scripts/download_models.py (face recognition off)",
                        settings.models_dir)

    @property
    def available(self) -> bool:
        return self.backend is not None

    @property
    def model_name(self) -> str | None:
        return self.backend.name if self.backend else None

    @property
    def threshold(self) -> float:
        if settings.face_match_threshold > 0:
            return settings.face_match_threshold
        return self.backend.default_threshold if self.backend else 1.0

    # ---------- detection + quality ----------
    def detect(self, img: np.ndarray) -> list[FaceObs]:
        if not self.available:
            return []
        with self._lock:
            return self.backend.detect(img)

    def analyze(self, img: np.ndarray, face: FaceObs, want_embedding: bool = True) -> FaceObs:
        """Quality-assess a face and, if it passes (and an embedding is wanted), compute its embedding."""
        with self._lock:
            aligned = self.backend.aligned(img, face)
            assess_quality(face, aligned, settings.face_min_px, settings.face_min_sharpness,
                           settings.face_max_yaw, settings.face_min_score)
            if face.quality_ok and want_embedding:
                face.embedding = self.backend.embed(img, face, aligned)
        return face

    # ---------- enrollment ----------
    def embed_largest(self, img: np.ndarray, strict: bool = False) -> np.ndarray | None:
        emb, _ = self.enroll_face(img, strict)
        return emb

    def enroll_face(self, img: np.ndarray, strict: bool = True) -> tuple[np.ndarray | None, str]:
        """Embedding of the biggest face in an enrollment photo + a human-readable status."""
        if not self.available:
            return None, "face models not installed"
        faces = self.detect(img)
        if not faces:
            return None, "no face found"
        face = max(faces, key=lambda f: f.size)
        with self._lock:
            aligned = self.backend.aligned(img, face)
            assess_quality(face, aligned, min(settings.face_min_px, 40), settings.face_min_sharpness * 0.6,
                           max(settings.face_max_yaw, 40), 0.5)
            if strict and not face.quality_ok:
                return None, f"face rejected: {face.reject}"
            return self.backend.embed(img, face, aligned), "ok"

    # ---------- matching ----------
    def set_gallery(self, gallery: list[tuple[int, str, np.ndarray]]) -> None:
        dim = self.backend.dim if self.backend else None
        rows = [(pid, name, g) for pid, name, g in gallery if dim is None or g.shape[0] == dim]
        self.gallery_ids = [(pid, name) for pid, name, _ in rows]
        self.gallery = np.stack([g / (np.linalg.norm(g) + 1e-9) for _, _, g in rows]).astype(np.float32) \
            if rows else np.empty((0, dim or 1), dtype=np.float32)

    def match(self, emb: np.ndarray) -> list[tuple[int, str, float]]:
        """Best similarity per enrolled person, highest first."""
        if not len(self.gallery_ids):
            return []
        sims = self.gallery @ emb
        best: dict[int, tuple[int, str, float]] = {}
        for (pid, name), s in zip(self.gallery_ids, sims):
            if pid not in best or s > best[pid][2]:
                best[pid] = (pid, name, float(s))
        return sorted(best.values(), key=lambda t: -t[2])

    def identify(self, frame: np.ndarray, bbox) -> tuple[int, str, float] | None:
        """Back-compat helper: best confident match for the largest good face inside a box."""
        if not self.available or not self.gallery_ids:
            return None
        x1, y1, x2, y2 = map(int, bbox)
        crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
        if crop.size == 0:
            return None
        faces = self.detect(crop)
        if not faces:
            return None
        face = self.analyze(crop, max(faces, key=lambda f: f.size))
        if face.embedding is None:
            return None
        ranked = self.match(face.embedding)
        return ranked[0] if ranked and ranked[0][2] >= self.threshold else None


@dataclass
class _Votes:
    sims: dict[int, list[float]] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)
    observations: int = 0
    confirmed: tuple[int, str, float] | None = None
    last_embed_frame: int = -1000


class IdentityVoter:
    """Accumulates per-track face matches and confirms an identity only when the evidence is consistent."""

    def __init__(self, threshold: float, strong_margin: float = 0.12, min_votes: int = 2,
                 runner_up_margin: float = 0.05, window: int = 12) -> None:
        self.threshold = threshold
        self.strong = threshold + strong_margin
        self.min_votes = min_votes
        self.margin = runner_up_margin
        self.window = window
        self.tracks: dict[int, _Votes] = {}

    def should_embed(self, track_id: int, frame_no: int, every_confirmed: int = 10) -> bool:
        v = self.tracks.get(track_id)
        if v is None or v.confirmed is None:
            return True
        return frame_no - v.last_embed_frame >= every_confirmed  # periodic re-verification

    def add(self, track_id: int, ranked: list[tuple[int, str, float]], frame_no: int) -> tuple[tuple[int, str, float] | None, bool]:
        """Feed one quality-passed observation. Returns (current identity, newly_confirmed?)."""
        v = self.tracks.setdefault(track_id, _Votes())
        v.observations += 1
        v.last_embed_frame = frame_no
        for pid, name, sim in ranked[:3]:
            v.sims.setdefault(pid, []).append(sim)
            v.sims[pid] = v.sims[pid][-self.window:]
            v.names[pid] = name
        # people not seen in this observation get a 0 so stale votes decay
        for pid in v.sims:
            if pid not in {r[0] for r in ranked[:3]}:
                v.sims[pid] = (v.sims[pid] + [0.0])[-self.window:]
        scores = {pid: float(np.mean(sorted(s, reverse=True)[:5])) for pid, s in v.sims.items()}
        if not scores:
            return v.confirmed, False
        order = sorted(scores, key=lambda p: -scores[p])
        best = order[0]
        second = scores[order[1]] if len(order) > 1 else 0.0
        n_good = sum(1 for s in v.sims[best] if s >= self.threshold)
        top = max(v.sims[best])
        ok = scores[best] >= self.threshold * 0.9 and scores[best] - second >= self.margin and (
            n_good >= self.min_votes or top >= self.strong)
        newly = False
        if ok:
            ident = (best, v.names[best], round(top, 3))
            newly = v.confirmed is None or v.confirmed[0] != best
            v.confirmed = ident
        elif v.confirmed and scores.get(v.confirmed[0], 0) < self.threshold * 0.6:
            v.confirmed = None  # evidence turned against the earlier identity
        return v.confirmed, newly

    def get(self, track_id: int) -> tuple[int, str, float] | None:
        v = self.tracks.get(track_id)
        return v.confirmed if v else None

    def forget(self, alive: set[int]) -> None:
        for tid in [t for t in self.tracks if t not in alive]:
            del self.tracks[tid]


_instance: FaceRecognizer | None = None
_instance_lock = threading.Lock()


def get_face_recognizer() -> FaceRecognizer:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = FaceRecognizer()
    return _instance
