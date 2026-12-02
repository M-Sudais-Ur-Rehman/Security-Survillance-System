"""Person detection + multi-person pose + tracking in one pass using YOLO11-pose and ByteTrack.

We use YOLO-pose rather than MediaPipe because it handles many people per frame and gives
stable track IDs, which the action / interaction / anomaly modules need. One instance per
device so each camera keeps its own tracker state.

Backends, chosen from POSE_MODEL and POSE_DEVICE:
  * *.pt / *_openvino_model  -> ultralytics (PyTorch on CUDA / ROCm / MPS / CPU, or OpenVINO on CPU)
  * *.onnx                   -> ONNX Runtime (pose_onnx.py): DirectML for AMD/Intel GPUs on Windows,
                                CUDA / ROCm providers, or CPU
Model size is just the file: yolo11n/s/m/l/x-pose (n = fastest, x = most accurate).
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


def _ultralytics_device(pref: str) -> tuple[str, bool]:
    """POSE_DEVICE -> (ultralytics device string, use_half)."""
    pref = (pref or "auto").lower()
    try:
        import torch

        cuda = torch.cuda.is_available()  # True for NVIDIA CUDA and AMD ROCm builds
    except ImportError:
        cuda = False
    if pref in ("directml", "dml"):
        log.warning("PyTorch .pt models cannot use DirectML: export to ONNX (scripts/export_pose.py) and set "
                    "POSE_MODEL=<name>.onnx. Using CPU for now.")
        return "cpu", False
    if pref.startswith("cuda:") and cuda:
        return pref.split(":")[1], settings.pose_half
    if pref in ("auto", "cuda", "rocm") and cuda:
        return "0", settings.pose_half
    if pref in ("auto", "mps"):
        try:
            import torch

            if torch.backends.mps.is_available():
                return "mps", False
        except (ImportError, AttributeError):
            pass
    return "cpu", False


def _resolve_weights() -> str:
    p = settings.models_dir / settings.pose_model
    return str(p) if p.exists() else settings.pose_model


def describe_backend() -> dict:
    name = settings.pose_model
    if name.endswith(".onnx"):
        try:
            from .learning.devices import onnx_providers

            return {"model": name, "backend": "onnxruntime", "device": onnx_providers(settings.pose_device)[0]}
        except ImportError:
            return {"model": name, "backend": "onnxruntime (not installed)"}
    if "openvino" in name:
        return {"model": name, "backend": "openvino", "device": "cpu"}
    dev, half = _ultralytics_device(settings.pose_device)
    return {"model": name, "backend": "ultralytics", "device": dev, "half": half}


class PoseTracker:
    def __init__(self) -> None:
        self.model = None
        self.onnx = None
        if not settings.ml_enabled:
            log.warning("ML disabled: person detection is off")
            return
        weights = _resolve_weights()
        if weights.endswith(".onnx"):
            try:
                from .pose_onnx import OnnxPose

                self.onnx = OnnxPose(weights, settings.pose_imgsz, settings.pose_device, conf=settings.pose_conf)
            except ImportError:
                log.warning("onnxruntime not installed (pip install onnxruntime-directml): person detection is off")
            return
        if YOLO is None:
            log.warning("ultralytics not available: person detection is off")
            return
        self.model = YOLO(weights, task="pose")
        self.device, self.half = ("cpu", False) if "openvino" in weights else _ultralytics_device(settings.pose_device)
        log.info("pose model %s on %s%s", weights, self.device, " fp16" if self.half else "")

    @property
    def available(self) -> bool:
        return self.model is not None or self.onnx is not None

    def reset(self) -> None:
        """Forget all tracks (e.g. between videos when importing a dataset)."""
        if self.onnx is not None:
            self.onnx.reset()
        elif self.model is not None and getattr(self.model, "predictor", None) is not None:
            for t in getattr(self.model.predictor, "trackers", []) or []:
                t.reset()

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        if self.onnx is not None:
            return self.onnx(frame)
        if self.model is None:
            return []
        extra = {"half": True} if self.half else {}  # only pass when used: newer ultralytics warns on half=False
        res = self.model.track(frame, persist=True, classes=[0], conf=settings.pose_conf, tracker="bytetrack.yaml", verbose=False,
                               imgsz=settings.pose_imgsz, device=self.device, **extra)[0]
        if res.boxes is None or res.boxes.id is None:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        ids = res.boxes.id.int().cpu().tolist()
        confs = res.boxes.conf.cpu().numpy()
        kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else [None] * len(ids)
        return [Detection(track_id=i, bbox=tuple(map(float, b)), conf=float(c), keypoints=k)
                for i, b, c, k in zip(ids, boxes, confs, kps)]
