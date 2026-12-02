"""Export a YOLO11-pose model for fast inference and benchmark it.

  python scripts/export_pose.py --model yolo11m-pose.pt --format onnx --imgsz 640
  python scripts/export_pose.py --model yolo11n-pose.pt --format openvino --imgsz 480   (Intel CPU laptops)
  python scripts/export_pose.py --bench-only --model yolo11m-pose.onnx --device directml

Which to pick:
  * AMD / Intel GPU on Windows (e.g. RX 6600): --format onnx, then
        pip uninstall -y onnxruntime && pip install onnxruntime-directml
        POSE_MODEL=yolo11m-pose.onnx  POSE_DEVICE=directml
  * NVIDIA (CUDA) or AMD on Linux (ROCm PyTorch): keep the .pt, POSE_DEVICE=auto (fp16 is used)
  * CPU only: --format openvino (Intel) or onnx, with a smaller model (n/s) and --imgsz 480
Model sizes, fastest to most accurate: yolo11n-pose, s, m, l, x.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))


def bench(model_path: str, device: str, imgsz: int, n: int = 50) -> float:
    import cv2

    from app.config import settings

    settings.pose_model, settings.pose_device, settings.pose_imgsz = model_path, device, imgsz
    from app.ml.pose_tracker import PoseTracker, describe_backend

    pt = PoseTracker()
    rng = np.random.default_rng(0)
    frame = (rng.random((480, 640, 3)) * 255).astype(np.uint8)
    sample = Path(__file__).with_name("bench.jpg")
    if sample.exists():
        frame = cv2.resize(cv2.imread(str(sample)), (640, 480))
    for _ in range(5):
        pt(frame)
    t0 = time.perf_counter()
    for _ in range(n):
        pt(frame)
    fps = n / (time.perf_counter() - t0)
    print(f"{model_path:40s} {describe_backend()} -> {fps:.1f} fps")
    return fps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--format", default="onnx", choices=["onnx", "openvino"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto", help="device for the benchmark: auto | directml | cuda | rocm | cpu")
    ap.add_argument("--bench-only", action="store_true")
    args = ap.parse_args()
    from app.config import settings

    MODELS = settings.models_dir  # MODELS_DIR from .env (default backend/models)

    if args.bench_only:
        bench(args.model, args.device, args.imgsz)
        return

    from ultralytics import YOLO

    src = MODELS / args.model
    model = YOLO(str(src) if src.exists() else args.model)
    if not src.exists() and Path(args.model).exists():
        shutil.move(args.model, src)
    out = Path(model.export(format=args.format, imgsz=args.imgsz, dynamic=False, simplify=True,
                            opset=17 if args.format == "onnx" else None))
    dest = MODELS / out.name
    if out.resolve() != dest.resolve():
        if dest.exists():
            shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
        shutil.move(str(out), dest)
    print(f"\nexported -> {dest}")
    print("benchmark:")
    bench(args.model, "cpu", args.imgsz)
    bench(dest.name, args.device, args.imgsz)
    print(f"\nPut this in backend/.env:\n  POSE_MODEL={dest.name}\n  POSE_IMGSZ={args.imgsz}")
    if args.format == "onnx":
        print("  POSE_DEVICE=directml   # AMD/Intel GPU on Windows (needs onnxruntime-directml)")


if __name__ == "__main__":
    main()
