"""Real-video regression benchmark for action / incident recognition.

  python scripts/benchmark_clips.py --download                 # fetch the public clips in benchmarks/clips.json
  python scripts/benchmark_clips.py                            # score the live model (or rules if v0 is active)
  python scripts/benchmark_clips.py --version 0                # score the rules
  python scripts/benchmark_clips.py --save-samples             # also add the labelled windows to the dataset

Reports, per run:
  * accuracy per label on hand-labelled segments (+ the most frequent confusions)
  * flicker: action label changes per tracked person per minute (lower = steadier)
  * false alarms per minute on "negative" clips (no falls / fights there, so every alarm is wrong)
Runs the same pose model, tracker, recognizers and anomaly rules as the live pipeline, at --fps.
"""
import argparse
import json
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import cv2

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
SPEC = BACKEND / "benchmarks" / "clips.json"
ALARM_TYPES = {"falling", "fall", "lying", "punching", "kicking", "fighting", "fight", "pushing", "hands_up"}
FALL_TYPES = {"falling", "fall"}
COOLDOWN = 20.0  # same de-duplication as EventService


def download(spec: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for c in spec["clips"]:
        dest = folder / c["file"]
        if dest.exists():
            print(f"ok   {c['file']}")
            continue
        print(f"get  {c['url']}")
        urllib.request.urlretrieve(c["url"], dest)


def gt_for(clip: dict, frame: int) -> list[dict]:
    return [s for s in clip.get("segments", []) if s["start"] <= frame <= s["end"]]


def pick(dets, region, w, h):
    cands = [d for d in dets if region is None or
             (region[0] <= d.center[0] / w <= region[2] and region[1] <= d.center[1] / h <= region[3])]
    return max(cands, key=lambda d: d.height, default=None)


def run_clip(clip: dict, path: Path, fps: float, pose, save: bool) -> dict:
    from app.ml.anomaly import AnomalyDetector
    from app.ml.learning.dataset import add_sample
    from app.ml.learning.live import LearnedActionRecognizer, LearnedInteractionDetector
    from app.ml.learning.windows import duration

    pose.reset()
    actions = LearnedActionRecognizer()
    inter = LearnedInteractionDetector(actions)
    anomalies = AnomalyDetector()
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(src_fps / fps))
    conf = Counter()
    last_label: dict[int, str] = {}
    switches, track_time = 0, defaultdict(float)
    alarms, last_alarm, fall_frames = Counter(), {}, []
    last_saved = defaultdict(lambda: -1e9)
    seg_idx = {id(s): k for k, s in enumerate(clip.get("segments", []))}
    i, t_proc = -1, 0.0
    while True:
        if not cap.grab():
            break
        i += 1
        if i % step:
            continue
        ok, img = cap.retrieve()
        if not ok:
            break
        h, w = img.shape[:2]
        now = 1e6 + i / src_fps  # video time (rules treat 0 as "wall clock")
        t0 = time.perf_counter()
        dets = pose(img)
        actions(dets, now)
        events = inter(dets, now) + anomalies(dets, now, (w, h))
        from app.config import settings as cfg
        from app.services.pipeline import pose_ok
        events += [type("E", (), {"type": d.action, "track_id": d.track_id})() for d in dets  # same gate as live
                   if pose_ok(d) and (d.action_conf is None or d.action_conf >= cfg.action_event_min_conf)]
        t_proc += time.perf_counter() - t0
        for d in dets:
            track_time[d.track_id] += step / src_fps
            if d.track_id in last_label and last_label[d.track_id] != d.action:
                switches += 1
            last_label[d.track_id] = d.action
        for ev in events:
            if ev.type in ALARM_TYPES:
                key = (ev.type, ev.track_id)
                if now - last_alarm.get(key, -1e9) >= COOLDOWN:
                    last_alarm[key] = now
                    alarms[ev.type] += 1
                    if ev.type in FALL_TYPES:
                        fall_frames.append(i)
        for seg in gt_for(clip, i):
            d = pick(dets, seg.get("region"), w, h)
            pred = d.action if d is not None else "<missed>"
            conf[(seg["label"], pred)] += 1
            if save and d is not None and now - last_saved[id(seg)] >= 0.5:
                win = actions.window(d.track_id)
                if win is not None and duration(win) >= 1.0:
                    add_sample("action", win, seg["label"], "imported", f"bench:{clip['name']}:{seg_idx[id(seg)]}")
                    last_saved[id(seg)] = now
    cap.release()
    minutes = (i + 1) / src_fps / 60
    return {"confusion": conf, "switches": switches, "track_minutes": sum(track_time.values()) / 60,
            "alarms": alarms, "minutes": minutes, "fall_frames": fall_frames, "fps": (i // step + 1) / max(t_proc, 1e-6)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, default=BACKEND / "data" / "benchmark_clips")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--fps", type=float, default=6.0, help="analysed frames per second (live default is 5)")
    ap.add_argument("--version", type=int, help="action model version to score (default: the active one; 0 = rules)")
    ap.add_argument("--only", help="comma list of clip names")
    ap.add_argument("--save-samples", action="store_true", help="store labelled segment windows as training samples")
    ap.add_argument("--json", type=Path, help="write the summary here")
    args = ap.parse_args()
    spec = json.loads(SPEC.read_text())
    if args.download:
        download(spec, args.clips)
        return

    import app.models  # noqa: F401  (register tables before create_all)
    from app.db import Base, engine
    from app.ml.learning.registry import get_registry
    from app.ml.pose_tracker import PoseTracker

    Base.metadata.create_all(engine)
    reg = get_registry("action")
    if args.version is not None:  # pin a version for this process only (does not change the live model)
        clf = None if args.version == 0 else reg.load(args.version)
        reg.current = lambda: (args.version, clf)
    pose = PoseTracker()
    if not pose.available:
        sys.exit("pose model not available")

    total, summary = Counter(), {"version": reg.current()[0], "clips": {}}
    sw = tm = am = 0.0
    alarms_all = Counter()
    falls_expected = falls_hit = 0
    for clip in spec["clips"]:
        if args.only and clip["name"] not in args.only.split(","):
            continue
        path = args.clips / clip["file"]
        if not path.exists():
            print(f"skip {clip['name']}: {path} missing (run with --download)")
            continue
        r = run_clip(clip, path, args.fps, pose, args.save_samples)
        total.update(r["confusion"])
        sw += r["switches"]; tm += r["track_minutes"]
        n = sum(r["confusion"].values()); ok = sum(v for (g, p), v in r["confusion"].items() if g == p)
        line = {"accuracy": round(ok / n, 3) if n else None, "labelled_frames": n,
                "flicker_per_person_min": round(r["switches"] / max(r["track_minutes"], 1e-6), 2),
                "pipeline_fps": round(r["fps"], 1)}
        if clip.get("expect_fall"):
            a, b = clip["expect_fall"]
            hit = any(a <= f <= b for f in r["fall_frames"])
            line["fall_detected"] = hit
            falls_expected += 1
            falls_hit += hit
        if clip.get("negative"):
            am += r["minutes"]; alarms_all.update(r["alarms"])
            line["false_alarms"] = dict(r["alarms"])
            line["false_alarms_per_min"] = round(sum(r["alarms"].values()) / max(r["minutes"], 1e-6), 2)
        summary["clips"][clip["name"]] = line
        print(f"{clip['name']:22s} {json.dumps(line)}")

    per_label = defaultdict(lambda: [0, 0])
    for (g, p), v in total.items():
        per_label[g][1] += v
        if g == p:
            per_label[g][0] += v
    summary["per_label_accuracy"] = {g: round(a / n, 3) for g, (a, n) in sorted(per_label.items())}
    summary["confusions"] = [f"{g}->{p}: {v}" for (g, p), v in total.most_common() if g != p][:10]
    n = sum(total.values())
    summary["accuracy"] = round(sum(v for (g, p), v in total.items() if g == p) / n, 3) if n else None
    summary["balanced_accuracy"] = round(sum(a / n for a, n in per_label.values()) / len(per_label), 3) if per_label else None
    summary["flicker_per_person_min"] = round(sw / max(tm, 1e-6), 2)
    summary["false_alarms_per_min"] = round(sum(alarms_all.values()) / max(am, 1e-6), 2)
    summary["false_alarms"] = dict(alarms_all)
    summary["fall_recall"] = f"{falls_hit}/{falls_expected}"
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=2))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
