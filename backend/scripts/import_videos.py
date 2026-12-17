"""Bootstrap the action / interaction dataset from labelled videos (public datasets or your own clips).

Runs the same pose model + tracker as the live system over each video, cuts 2 s keypoint windows every
--stride seconds and stores them as "imported" samples, so the first model can be trained before any
operator feedback exists. Each video is one group (never split across train / holdout).

  python scripts/import_videos.py --preset folders  --root D:\\clips          (D:\\clips\\<label>\\*.mp4)
  python scripts/import_videos.py --preset hmdb51   --root D:\\datasets\\hmdb51
  python scripts/import_videos.py --preset hmdb51-interaction --root D:\\datasets\\hmdb51
  python scripts/import_videos.py --preset hockey   --root D:\\datasets\\hockey_fights
  python scripts/import_videos.py --preset rwf2000  --root D:\\datasets\\RWF-2000
  python scripts/import_videos.py --preset le2i     --root D:\\datasets\\le2i
  python scripts/import_videos.py --preset urfall   --root D:\\datasets\\urfall --labels-csv urfall-cam0-falls.csv

Then train:  python scripts/train_actions.py --task action     (or the "Retrain now" button)
See docs/ACTION_LEARNING.md for where to download each dataset.
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".mpeg", ".wmv"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}

# preset -> (task, [(regex on the path relative to --root, label)], first match wins)
from training.actions.sources import HMDB51  # noqa: E402  (class -> (task, label), shared with skeleton import)


def _hmdb(task: str) -> list[tuple[str, str]]:
    return [(rf"(^|/){re.escape(cls)}/", lab) for cls, (t, lab) in HMDB51.items() if t == task]


PRESETS = {
    "hmdb51": ("action", _hmdb("action")),
    "hmdb51-interaction": ("interaction", _hmdb("interaction")),
    "hockey": ("interaction", [(r"(^|/)fi[^/]*$", "fighting"), (r"(^|/)no[^/]*$", "no_interaction")]),
    "rwf2000": ("interaction", [(r"(^|/)nonfight/", "no_interaction"), (r"(^|/)fight/", "fighting")]),
    "le2i": ("action", []),  # per-frame labels from Annotation_files (see le2i_labels)
    "urfall": ("action", []),  # per-frame labels from --labels-csv
    "folders": ("action", []),  # parent folder name = label
}


def iter_media(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in VIDEO_EXT:
            yield p
        elif p.is_dir() and any(c.suffix.lower() in IMAGE_EXT for c in p.iterdir() if c.is_file()) \
                and not any(c.is_dir() for c in p.iterdir()):
            yield p  # folder of frames (e.g. UR Fall rgb sequences)


def frames(path: Path, src_fps_default: float):
    """Yield (frame_index, fps, image or None). None = skipped cheaply (caller decides via want())."""
    if path.is_dir():
        files = sorted(c for c in path.iterdir() if c.suffix.lower() in IMAGE_EXT)
        for i, f in enumerate(files):
            yield i, src_fps_default, f
        return
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or src_fps_default
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        yield i, fps, cap
        i += 1
    cap.release()


def le2i_labels(video: Path):
    """Le2i: Annotation_files/<video>.txt starts with the fall start and end frame numbers."""
    for ann in (video.parent.parent / "Annotation_files" / f"{video.stem}.txt",
                video.parent / "Annotation_files" / f"{video.stem}.txt"):
        if ann.exists():
            lines = ann.read_text(errors="ignore").split()
            try:
                start, end = int(lines[0]), int(lines[1])
            except (IndexError, ValueError):
                return None
            # Frames well before the fall (people walking, sitting, standing) and videos with no fall are kept
            # as "other". Dropping them (as before 2026-12-17) left falls as the only clips extracted with our
            # own pose model, and the model learned "YOLO-looking skeleton = fall" (96% falls on live video).
            if start <= 0:  # no fall in this video
                return lambda f: "other"
            return lambda f: ("falling" if start <= f + 1 <= end else "lying" if f + 1 > end + 15
                              else "other" if f + 1 < start - 15 else None)
    return None


def urfall_labels(csv_path: Path):
    """UR Fall csv rows: sequence name, frame number (1-based), label (-1 not lying, 0 falling, 1 lying), ..."""
    table: dict[str, dict[int, str]] = defaultdict(dict)
    with open(csv_path, newline="") as f:
        for row in csv.reader(f):
            try:
                name, frame, lab = row[0].strip(), int(row[1]), int(row[2])
            except (IndexError, ValueError):
                continue
            if lab in (0, 1):
                table[name][frame] = "falling" if lab == 0 else "lying"
    def for_video(video: Path):
        m = re.match(r"((?:fall|adl)-\d+)", video.name)
        if not m or m.group(1) not in table:
            return None
        lab = table[m.group(1)]
        return lambda f: lab.get(f + 1)
    return for_video


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--preset", default="folders", choices=sorted(PRESETS))
    ap.add_argument("--task", choices=["action", "interaction"], help="override the preset's task (folders preset)")
    ap.add_argument("--labels-csv", type=Path, help="UR Fall per-frame label csv")
    ap.add_argument("--fps", type=float, default=10.0, help="frames analysed per second of video")
    ap.add_argument("--stride", type=float, default=0.5, help="seconds between saved windows")
    ap.add_argument("--max-per-video", type=int, default=12)
    ap.add_argument("--limit-per-label", type=int, default=0, help="max videos per label (0 = all)")
    ap.add_argument("--src-fps", type=float, default=30.0, help="frame rate of image-sequence folders")
    ap.add_argument("--dry-run", action="store_true", help="only show which videos map to which label")
    args = ap.parse_args()

    from app.config import settings

    task, rules = PRESETS[args.preset]
    task = args.task or task
    allowed = set(settings.labels_for(task))
    per_frame = None
    if args.preset == "urfall":
        if not args.labels_csv:
            ap.error("--labels-csv is required for urfall")
        per_frame = urfall_labels(args.labels_csv)
    elif args.preset == "le2i":
        per_frame = le2i_labels

    plan = []
    used = Counter()
    for media in iter_media(args.root):
        rel = media.relative_to(args.root).as_posix().lower()
        fn = None
        if per_frame:
            fn = per_frame(media)
            label = "per-frame" if fn else None
        elif args.preset == "folders":
            label = media.parent.name.lower()
            label = label if label in allowed else None
        else:
            label = next((lab for rx, lab in rules if re.search(rx, rel)), None)
        if not label:
            continue
        if args.limit_per_label and used[label] >= args.limit_per_label:
            continue
        used[label] += 1
        plan.append((media, label, fn))
    print(f"{len(plan)} videos for task '{task}': {dict(used)}")
    if args.dry_run or not plan:
        return

    import app.models  # noqa: F401  (register tables before create_all)
    from app.db import Base, engine
    from app.ml.learning.dataset import add_sample
    from app.ml.learning.live import TrackBuffer
    from app.ml.learning.windows import duration
    from app.ml.pose_tracker import PoseTracker

    Base.metadata.create_all(engine)
    pose = PoseTracker()
    if not pose.available:
        sys.exit("pose model not available (pip install ultralytics, or check POSE_MODEL)")
    saved = Counter()
    for k, (media, clip_label, fn) in enumerate(plan, 1):
        pose.reset()
        buf, last, n_saved = TrackBuffer(), -1e9, 0
        group = f"{args.preset}:{media.relative_to(args.root).as_posix()}"[-64:]
        step = None
        for i, fps, src in frames(media, args.src_fps):
            step = step or max(1, round(fps / args.fps))
            if i % step:
                continue
            img = cv2.imread(str(src)) if isinstance(src, Path) else src.retrieve()[1]
            if img is None:
                continue
            t = i / fps
            dets = pose(img)
            buf.add(dets, t)
            buf.prune(t)
            label = fn(i) if fn else clip_label
            if not label or label not in allowed or t - last < args.stride or n_saved >= args.max_per_video:
                continue
            people = sorted(dets, key=lambda d: d.height, reverse=True)
            if task == "action" and people:
                w = buf.window(people[0].track_id)
            elif task == "interaction" and len(people) >= 2:
                w = buf.pair_window(people[0].track_id, people[1].track_id)
            else:
                w = None
            if w is not None and duration(w) >= 1.0:
                add_sample(task, w, label, "imported", group)
                saved[label] += 1
                n_saved += 1
                last = t
        print(f"[{k}/{len(plan)}] {media.name}: {n_saved} windows")
    print(f"done: {dict(saved)}")


if __name__ == "__main__":
    main()
