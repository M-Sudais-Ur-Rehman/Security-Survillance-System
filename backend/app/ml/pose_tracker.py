"""Person detection + multi-person pose + tracking in one pass (YOLO11-pose + BoT-SORT/ByteTrack).

One instance per camera so each camera keeps its own tracker state.

Tracker choice (TRACKER=botsort|bytetrack):
* botsort (default): global camera-motion compensation (sparse optical flow), which keeps IDs
  stable when a handheld/mounted phone moves, plus appearance re-ID using the detector's own
  features (no extra model, nearly free) to re-attach people after short occlusions.
* bytetrack: motion only, slightly faster.

The tracker's lost-track buffer is sized in *seconds* (TRACK_BUFFER_SECONDS * PROCESS_FPS frames)
so it behaves the same whether the server analyses 2 or 20 frames per second. The `lap` package
must be installed (tracking silently stalls without it on some ultralytics versions).

Runtimes (POSE_RUNTIME, device from POSE_DEVICE, falling back to INFERENCE_DEVICE):
* .pt weights: PyTorch (CUDA / ROCm / MPS / CPU), or auto-exported to OpenVINO (CPU) or ONNX + DirectML.
* *.onnx: ultralytics with the ONNX Runtime session forced onto DirectML / CUDA (keeps BoT-SORT).
  POSE_RUNTIME=onnx-native uses our own ONNX Runtime decoder + ByteTrack instead (pose_onnx.py); it is
  also the automatic fallback when ultralytics is not installed.
Model size is just the file: yolo11n/s/m/l/x-pose (n = fastest, x = most accurate).
"""
from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path

import numpy as np

from ..config import settings
from .types import Detection

log = logging.getLogger(__name__)
TRACK_BUFFER_SECONDS = 6.0  # longer: short losses (turning, blur) at ~8 fps split one person into many tracks

try:
    from ultralytics import YOLO
except ImportError:  # ML extras not installed
    YOLO = None

_tracker_yaml_lock = threading.Lock()
_export_lock = threading.Lock()


def device_pref() -> str:
    """POSE_DEVICE if set, else INFERENCE_DEVICE; normalised to auto | cpu | cuda[:n] | dml | mps."""
    d = (settings.pose_device or settings.inference_device or "auto").lower()
    return {"directml": "dml", "rocm": "cuda", "": "auto"}.get(d, d)


def torch_device() -> str | None:
    d = device_pref()
    if d == "auto":
        return None  # ultralytics picks CUDA if available, else CPU
    if d == "dml":
        return "cpu"  # torch has no DirectML; use an exported ONNX model for GPU via ONNX Runtime
    return d


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and device_pref() not in ("cpu", "dml", "mps")
    except Exception:
        return False


def _dml_available() -> bool:
    try:
        import onnxruntime as ort
        return "DmlExecutionProvider" in ort.get_available_providers()
    except ImportError:
        return False


_ort_patch_lock = threading.Lock()
_ort_patched: dict[str, list[str]] = {}  # resolved model path -> providers to force


def _force_ort_providers(model_path: str, providers: list[str]) -> None:
    """Ultralytics' ONNX backend only knows CUDA/CoreML/CPU providers, so on an AMD/Intel GPU it
    silently runs on the CPU. Make every ONNX Runtime session created for `model_path` use `providers`
    (e.g. DirectML first) when ultralytics asks for the CPU. Outputs still come back as numpy arrays,
    so the rest of ultralytics (NMS, keypoints, tracker) is unchanged.

    The patch is permanent and limited to this model file on purpose: ultralytics builds a *new*
    session when model.track() first runs (after the warm-up predict). A patch that only lasted for
    the warm-up was gone by then, so the live tracker ran on the CPU (334 ms/frame for yolo11l on an
    RX 6600 instead of ~40 ms). Other sessions (faces, wearable model) are not touched."""
    import onnxruntime as ort

    with _ort_patch_lock:
        _ort_patched[str(Path(model_path).resolve()).lower()] = providers
        if getattr(ort.InferenceSession.__init__, "_pose_patch", False):
            return
        original = ort.InferenceSession.__init__

        def patched(self, path_or_bytes, sess_options=None, providers_arg=None, *args, **kwargs):
            provs = kwargs.pop("providers", providers_arg)
            if isinstance(path_or_bytes, (str, Path)) and provs in (None, ["CPUExecutionProvider"]):
                forced = _ort_patched.get(str(Path(path_or_bytes).resolve()).lower())
                if forced:
                    provs = forced
            original(self, path_or_bytes, sess_options, provs, *args, **kwargs)

        patched._pose_patch = True
        ort.InferenceSession.__init__ = patched


def resolve_weights() -> str:
    """Pick the runtime for the pose model (POSE_RUNTIME=auto|torch|openvino|onnx|dml).

    auto: PyTorch on a CUDA GPU; DirectML (ONNX Runtime) on AMD/Intel GPUs when
    onnxruntime-directml is installed; otherwise OpenVINO on CPU if installed (2-3x faster than
    PyTorch on CPU: ~22 ms vs ~55 ms per 640px frame for yolo11n-pose in our tests). The export
    happens once, into MODELS_DIR, on first start."""
    name = settings.pose_model
    path = settings.models_dir / name
    src = str(path) if path.exists() else name
    if not name.endswith(".pt"):
        return src  # already an exported model (.onnx, _openvino_model/, .engine)
    runtime = settings.pose_runtime.lower()
    if runtime == "auto":
        try:
            import torch
            gpu = torch.cuda.is_available() and device_pref() not in ("cpu", "dml")
        except Exception:
            gpu = False
        try:
            import openvino  # noqa: F401
            have_ov = True
        except ImportError:
            have_ov = False
        want_dml = device_pref() in ("auto", "dml", "directml")
        if gpu:
            runtime = "torch"
        elif want_dml and _dml_available():
            runtime = "dml"
        else:
            runtime = "openvino" if have_ov else "torch"
    if runtime == "torch":
        return src
    suffix = {"openvino": "_openvino_model", "onnx": ".onnx", "dml": ".onnx"}[runtime]
    exported = settings.models_dir / (Path(name).stem + suffix)
    with _export_lock:
        if not exported.exists():
            log.warning("Exporting %s to %s (one-time, ~20 s)...", name, runtime)
            fmt = "onnx" if runtime == "dml" else runtime
            out = Path(YOLO(src).export(format=fmt, imgsz=settings.pose_imgsz, verbose=False))
            if out.resolve() != exported.resolve():
                shutil.move(str(out), exported)
    return str(exported)


def tracker_config(fps: float, reid: bool = True) -> str:
    """Write (once per setting combo) a tracker YAML tuned for the analysis frame rate."""
    kind = "botsort" if settings.tracker.lower() == "botsort" else "bytetrack"
    buffer = max(15, int(round(TRACK_BUFFER_SECONDS * max(fps, 1.0))))
    lines = [
        f"tracker_type: {kind}",
        "track_high_thresh: 0.3",
        "track_low_thresh: 0.1",
        "new_track_thresh: 0.4",      # slightly stricter than default: fewer ghost tracks / ID churn
        f"track_buffer: {buffer}",
        "match_thresh: 0.85",         # low fps -> people move further between frames, allow looser IoU match
        "fuse_score: True",
    ]
    if kind == "botsort":
        lines += [
            "gmc_method: sparseOptFlow",
            "proximity_thresh: 0.5",
            "appearance_thresh: 0.75",
            # native re-ID reuses the PyTorch detector's features (free); exported models would need
            # a separate classifier, so re-ID is off for them and motion compensation does the work
            f"with_reid: {reid}",
            "model: auto",
        ]
    path = settings.data_dir / f"tracker_{kind}_{buffer}{'_reid' if reid else ''}.yaml"
    with _tracker_yaml_lock:
        path.write_text("\n".join(lines) + "\n")
    return str(path)


_last_runtime = {"runtime": "none"}


def describe_backend() -> dict:
    """What the pose model runs on (for /api/health and scripts/export_pose.py)."""
    return {"model": settings.pose_model, "runtime": _last_runtime["runtime"], "device": device_pref(),
            "tracker": settings.tracker, "imgsz": settings.pose_imgsz, "ultralytics": YOLO is not None}


class PoseTracker:
    def __init__(self) -> None:
        self.model = None
        self.onnx = None
        self.tracker_path: str | None = None
        self.runtime = "none"
        self.device = torch_device()
        if not settings.ml_enabled:
            log.warning("ML disabled: person detection is off")
            return
        native = settings.pose_runtime.lower() == "onnx-native" or (YOLO is None and settings.pose_model.endswith(".onnx"))
        if native:
            self._init_native_onnx()
            return
        if YOLO is None:
            log.warning("ultralytics not available: person detection is off")
            return
        try:
            weights = resolve_weights()
            self.model = YOLO(weights, task="pose")
            self.runtime = "torch" if weights.endswith(".pt") else Path(weights).suffix.lstrip(".") or "openvino"
            if weights.endswith(".onnx"):
                self._warmup_onnx(weights)
            self.tracker_path = tracker_config(settings.process_fps, reid=weights.endswith(".pt"))
            _last_runtime["runtime"] = self.runtime
            log.info("Pose model %s (%s), tracker %s", weights, self.runtime, self.tracker_path)
        except Exception:
            log.exception("could not load pose model %s", settings.pose_model)
            self.model = None

    def _init_native_onnx(self) -> None:
        path = settings.models_dir / settings.pose_model
        weights = str(path) if path.exists() else settings.pose_model
        if not weights.endswith(".onnx"):
            log.warning("POSE_RUNTIME=onnx-native needs an .onnx POSE_MODEL (scripts/export_pose.py)")
            return
        try:
            from .pose_onnx import OnnxPose
            self.onnx = OnnxPose(weights, settings.pose_imgsz, device_pref(), conf=settings.pose_conf)
            self.runtime = "onnx-native"
            _last_runtime["runtime"] = self.runtime
        except ImportError:
            log.warning("onnxruntime not installed (pip install onnxruntime-directml): person detection is off")
        except Exception:
            log.exception("could not load ONNX pose model %s", weights)

    def _warmup_onnx(self, weights: str) -> None:
        """Create the ONNX Runtime session now, with the best GPU provider (DirectML / CUDA)."""
        from .learning.devices import onnx_providers
        providers = onnx_providers(device_pref())
        dummy = np.zeros((settings.pose_imgsz, settings.pose_imgsz, 3), np.uint8)
        _force_ort_providers(weights, providers)
        self.model.predict(dummy, imgsz=settings.pose_imgsz, verbose=False)
        try:
            used = self.model.predictor.model.backend.session.get_providers()
        except AttributeError:
            try:
                used = self.model.predictor.model.session.get_providers()
            except AttributeError:
                used = providers
        if "DmlExecutionProvider" in used:
            self.runtime = "onnx-directml"
        elif "CUDAExecutionProvider" in used:
            self.runtime = "onnx-cuda"
        log.info("Pose ONNX session providers: %s", used)

    @property
    def available(self) -> bool:
        return self.model is not None or self.onnx is not None

    def reset(self) -> None:
        """Forget all tracks (e.g. the camera was offline for a long time, or between imported videos)."""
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
        kw = dict(persist=True, classes=[0], conf=settings.pose_conf, imgsz=settings.pose_imgsz,
                  tracker=self.tracker_path, verbose=False)
        if settings.pose_half and self.runtime == "torch" and _cuda():
            kw["half"] = True  # FP16 only helps on CUDA/ROCm; newer ultralytics warns otherwise
        if self.device:
            kw["device"] = self.device
        res = self.model.track(frame, **kw)[0]
        if res.boxes is None or res.boxes.id is None:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        ids = res.boxes.id.int().cpu().tolist()
        confs = res.boxes.conf.cpu().numpy()
        kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else [None] * len(ids)
        return [Detection(track_id=i, bbox=tuple(map(float, b)), conf=float(c), keypoints=k)
                for i, b, c, k in zip(ids, boxes, confs, kps)]
