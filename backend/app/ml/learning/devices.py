"""Pick the compute device for PyTorch models and ONNX Runtime sessions.

Preferences (POSE_DEVICE / ACTION_DEVICE): auto | cuda | rocm | directml | mps | cpu
  * cuda / rocm : NVIDIA CUDA or AMD ROCm builds of PyTorch (ROCm devices also appear as "cuda").
                  For an RX 6600 on Linux set HSA_OVERRIDE_GFX_VERSION=10.3.0.
  * directml    : any DirectX 12 GPU on Windows (AMD / Intel / NVIDIA) via torch-directml and
                  onnxruntime-directml.
  * auto        : cuda/rocm -> directml -> mps -> cpu, whichever is installed and working.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def torch_device(pref: str = "auto"):
    import torch

    pref = (pref or "auto").lower()
    if pref.startswith("cuda") or pref in ("rocm", "auto"):
        if torch.cuda.is_available():
            return torch.device(pref if pref.startswith("cuda:") else "cuda")
        if pref != "auto":
            log.warning("%s requested but torch.cuda is not available; trying other devices", pref)
    if pref in ("directml", "dml", "auto", "rocm") or pref.startswith("cuda"):
        try:
            import torch_directml  # type: ignore

            if torch_directml.is_available():
                return torch_directml.device()
        except ImportError:
            if pref in ("directml", "dml"):
                log.warning("directml requested but torch-directml is not installed; using CPU")
    if pref in ("mps", "auto") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(dev) -> str:
    s = str(dev)
    return "directml" if s.startswith("privateuseone") else s


def onnx_providers(pref: str = "auto") -> list[str]:
    """ONNX Runtime execution providers in priority order for the preference."""
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    pref = (pref or "auto").lower()
    order = {
        "cuda": ["CUDAExecutionProvider"],
        "rocm": ["ROCMExecutionProvider", "MIGraphXExecutionProvider"],
        "directml": ["DmlExecutionProvider"],
        "dml": ["DmlExecutionProvider"],
        "cpu": [],
    }.get(pref.split(":")[0], ["CUDAExecutionProvider", "ROCMExecutionProvider", "DmlExecutionProvider"])
    chosen = [p for p in order if p in avail]
    if pref not in ("auto", "cpu") and not chosen:
        log.warning("No ONNX Runtime provider for %s (available: %s); using CPU", pref, sorted(avail))
    return chosen + ["CPUExecutionProvider"]
