"""Turn downloaded skeleton datasets into training caches (step 1 of 2; step 2 is training.actions.train).

  cd backend
  python -m training.actions.build_cache --dataset ntu120 --pkl D:/datasets/skeleton/ntu120_2d.pkl
  python -m training.actions.build_cache --dataset hmdb51 --pkl D:/datasets/skeleton/hmdb51_2d.pkl
  python -m training.actions.build_cache --dataset ucf101 --pkl D:/datasets/skeleton/ucf101_2d.pkl
  python -m training.actions.build_cache --dataset k400 --pkl D:/datasets/skeleton/k400_2d.pkl \
         --kpfiles D:/datasets/skeleton/kpfiles --classes D:/datasets/skeleton/kinetics_400_labels.txt
  python -m training.actions.build_cache --dataset ntu120 --raw nturgbd_skeletons_s001_to_s017.zip \
         --raw nturgbd_skeletons_s018_to_s032.zip                   # raw Kinect release, read from the zips
  python -m training.actions.build_cache --dataset local          # our own recordings / reviewed events
  python -m training.actions.build_cache --dataset chad --root D:\\datasets\\CHAD_Meta   # real CCTV, normal people

Both tasks (action = one person, interaction = two people) are built unless --task is given. NTU120
contains all of NTU60, so only use one of them. Needs about 2x the pickle size in RAM (NTU120: ~16 GB).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.actions import skeletons  # noqa: E402

DEFAULT_CACHE = ROOT / "data" / "skeleton_cache"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["ntu60", "ntu120", "hmdb51", "ucf101", "k400", "local", "chad"])
    ap.add_argument("--root", type=Path, help="CHAD_Meta folder (annotations/, anomaly_labels/, splits/)")
    ap.add_argument("--max-per-video", type=int, default=40, help="CHAD: windows kept per video")
    ap.add_argument("--pkl", type=Path, help="the dataset's 2-D skeleton pickle")
    ap.add_argument("--raw", type=Path, action="append",
                    help="NTU raw Kinect skeleton zip or folder (repeat for both release zips), instead of --pkl")
    ap.add_argument("--task", choices=["action", "interaction"])
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--windows-per-clip", type=int, default=3)
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate of the skeleton sequences")
    ap.add_argument("--classes", type=Path, help="class names, one per line (Kinetics-400)")
    ap.add_argument("--kpfiles", type=Path, help="Kinetics-400 keypoint files folder")
    ap.add_argument("--neg-pairs", type=int, default=6000,
                    help="synthetic no_interaction pairs from single-person clips (interaction task)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.dataset == "chad":
        from training.actions import chad

        if not args.root or not args.root.exists():
            raise SystemExit(f"--root not found: {args.root}")
        chad.build_cache(args.root, args.cache, max_per_video=args.max_per_video, fps=args.fps)
        return
    tasks = [args.task] if args.task else ["action", "interaction"]
    data = None
    if args.raw:
        if not args.dataset.startswith("ntu"):
            raise SystemExit("--raw is for the NTU skeleton zips")
        from training.actions import ntu_raw

        data = ntu_raw.load(args.raw, ntu60=args.dataset == "ntu60")
    elif args.dataset != "local":
        if not args.pkl or not args.pkl.exists():
            raise SystemExit(f"--pkl not found: {args.pkl}")
        data = skeletons.load_pickle(args.pkl)
    for task in tasks:
        if args.dataset == "local":
            skeletons.local_cache(args.cache, task)
            continue
        names = [l.strip() for l in args.classes.read_text().splitlines() if l.strip()] if args.classes else None
        skeletons.build_cache(args.dataset, args.pkl, args.cache, task, windows_per_clip=args.windows_per_clip,
                              fps=args.fps, class_names=names, kpfiles=args.kpfiles,
                              neg_pairs=args.neg_pairs if task == "interaction" else 0, data=data)


if __name__ == "__main__":
    main()
