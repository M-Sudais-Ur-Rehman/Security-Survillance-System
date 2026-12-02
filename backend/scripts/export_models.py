"""Export the pose model to a faster runtime format, then point POSE_MODEL at the result.

  python scripts/export_models.py openvino   # Intel CPUs/iGPUs: usually 2-3x faster than PyTorch on CPU
  python scripts/export_models.py onnx       # ONNX Runtime (CPU / CUDA)
  python scripts/export_models.py onnx --model yolo11s-pose.pt --imgsz 640

Then in backend/.env:  POSE_MODEL=yolo11n-pose_openvino_model   (or yolo11n-pose.onnx)
"""
import argparse
import shutil
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("format", choices=["onnx", "openvino", "engine"])
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true")
    args = ap.parse_args()
    from ultralytics import YOLO
    src = MODELS / args.model
    model = YOLO(str(src) if src.exists() else args.model)
    out = Path(model.export(format=args.format, imgsz=args.imgsz, half=args.half, dynamic=False, simplify=True))
    dest = MODELS / out.name
    if out.resolve() != dest.resolve():
        if dest.exists():
            shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
        shutil.move(str(out), dest)
    print(f"\nExported -> {dest}\nSet POSE_MODEL={dest.name} in backend/.env")


if __name__ == "__main__":
    main()
