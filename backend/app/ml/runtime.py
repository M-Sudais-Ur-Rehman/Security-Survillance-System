"""ONNX Runtime session factory with hardware auto-selection.

The research PC has an AMD RX 6600, the laptop has no discrete GPU, a deployment box may have
NVIDIA. One exported .onnx model runs on all of them; we just pick the best execution provider:

  Windows + AMD/Intel/NVIDIA : pip install onnxruntime-directml   -> DmlExecutionProvider
  Linux   + AMD (ROCm 6.x)   : pip install onnxruntime-rocm       -> ROCMExecutionProvider / MIGraphX
  NVIDIA (CUDA 12)           : pip install onnxruntime-gpu        -> CUDAExecutionProvider
  anything                   : pip install onnxruntime            -> CPUExecutionProvider

Setting ML_DEVICE=cpu|dml|rocm|cuda|auto (default auto) overrides the choice.
"""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional dependency
    ort = None

PREFERENCE = {
    "auto": ["DmlExecutionProvider", "MIGraphXExecutionProvider", "ROCMExecutionProvider", "CUDAExecutionProvider",
             "CoreMLExecutionProvider", "CPUExecutionProvider"],
    "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
    "rocm": ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "cpu": ["CPUExecutionProvider"],
}


def available_providers() -> list[str]:
    return list(ort.get_available_providers()) if ort else []


def create_session(path: Path | str, device: str = "auto", small_model: bool = True):
    """Create an InferenceSession. Tiny models (IMU HAR) default to CPU: GPU launch overhead
    exceeds the compute for a 128x8 window, and it keeps the GPU free for YOLO."""
    if ort is None:
        raise RuntimeError("onnxruntime is not installed")
    avail = set(ort.get_available_providers())
    wanted = PREFERENCE.get(device, PREFERENCE["auto"])
    if small_model and device == "auto":
        wanted = ["CPUExecutionProvider"]
    providers = [p for p in wanted if p in avail] or ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1 if small_model else 0
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
    log.info("ONNX model %s on %s", Path(path).name, sess.get_providers()[0])
    return sess
