"""Download ML model weights into backend/models/.

  python scripts/download_models.py
"""
import sys
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
FILES = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    for name, url in FILES.items():
        dest = MODELS / name
        if dest.exists():
            print(f"ok   {name}")
            continue
        print(f"get  {name} ...")
        urllib.request.urlretrieve(url, dest)
    # YOLO11-pose weights are fetched by ultralytics on first use; trigger it now so the demo starts fast.
    try:
        from ultralytics import YOLO
        YOLO(str(MODELS / "yolo11n-pose.pt") if (MODELS / "yolo11n-pose.pt").exists() else "yolo11n-pose.pt")
        print("ok   yolo11n-pose.pt")
    except ImportError:
        print("ultralytics not installed; skipping YOLO weights", file=sys.stderr)


if __name__ == "__main__":
    main()
