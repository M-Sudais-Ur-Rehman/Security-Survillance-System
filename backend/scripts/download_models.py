"""Download ML model weights into backend/models/.

  python scripts/download_models.py            # pose + both face packs + OpenCV fallback
  python scripts/download_models.py --small    # CPU-only laptop: skip the large buffalo_l pack
  python scripts/download_models.py --reid     # also the body re-ID model (keeps numbers for people whose
                                               # face is not visible; Intel Open Model Zoo, Apache-2.0)

Face packs (InsightFace, ONNX):  buffalo_s = SCRFD-500M + MobileFaceNet (fast, CPU)
                                 buffalo_l = SCRFD-10G + ArcFace R50 (accurate, GPU)
Only the detector + recognizer files are extracted (the zips also hold landmark/age models).
"""
import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
FILES = {
    "face_detection_yunet_2023mar.onnx":
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
PACKS = {
    "buffalo_s": ("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip",
                  ["det_500m.onnx", "w600k_mbf.onnx"]),
    "buffalo_l": ("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
                  ["det_10g.onnx", "w600k_r50.onnx"]),
}
REID_NAME = "person-reidentification-retail-0288"
REID_BASE = ("https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/"
             f"{REID_NAME}/FP16/{REID_NAME}")


def fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"get  {dest.name} ...", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true", help="skip buffalo_l (large, GPU-oriented)")
    ap.add_argument("--reid", action="store_true", help="also fetch the body re-ID model (OpenVINO, CPU)")
    args = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    if args.reid:
        folder = MODELS / "reid"
        folder.mkdir(exist_ok=True)
        for ext in (".xml", ".bin"):
            dest = folder / f"{REID_NAME}{ext}"
            if dest.exists():
                print(f"ok   {dest.name}")
            else:
                fetch(REID_BASE + ext, dest)
    for name, url in FILES.items():
        dest = MODELS / name
        if dest.exists():
            print(f"ok   {name}")
        else:
            fetch(url, dest)
    for pack, (url, wanted) in PACKS.items():
        if args.small and pack == "buffalo_l":
            continue
        folder = MODELS / pack
        if all((folder / f).exists() for f in wanted):
            print(f"ok   {pack}")
            continue
        folder.mkdir(exist_ok=True)
        zpath = MODELS / f"{pack}.zip"
        fetch(url, zpath)
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                if Path(member).name in wanted:
                    with z.open(member) as src, open(folder / Path(member).name, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        zpath.unlink()
        print(f"ok   {pack}")
    # YOLO11-pose weights are fetched by ultralytics on first use; trigger it now so the demo starts fast.
    try:
        from ultralytics import YOLO
        for w in ("yolo11n-pose.pt",):
            if not (MODELS / w).exists():
                YOLO(w)
                if Path(w).exists():
                    shutil.move(w, MODELS / w)
            print(f"ok   {w}")
    except ImportError:
        print("ultralytics not installed; skipping YOLO weights", file=sys.stderr)


if __name__ == "__main__":
    main()
