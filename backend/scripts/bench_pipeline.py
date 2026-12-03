"""Offline benchmark of the camera analysis stack on a video file (no server needed).

Runs low-light enhancement + YOLO pose + tracker + face stage at a chosen analysis rate and reports
speed and tracking stability (unique track ids, track fragments, face boxes, identities).

  python scripts/bench_pipeline.py clip.mp4 [--fps 5] [--seconds 60] [--runtime auto|torch|openvino]
                                            [--tracker botsort|bytetrack] [--enroll face.jpg:Name ...]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=5.0, help="analysis rate (frames per second of video)")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--runtime", default=None)
    ap.add_argument("--tracker", default=None)
    ap.add_argument("--dark", type=float, default=1.0, help="multiply brightness (e.g. 0.25) to simulate night")
    ap.add_argument("--enroll", nargs="*", default=[], help="image:Name pairs to enroll before running")
    a = ap.parse_args()

    from app.config import settings
    if a.runtime:
        settings.pose_runtime = a.runtime
    if a.tracker:
        settings.tracker = a.tracker
    settings.process_fps = a.fps
    from app.camera.enhance import LowLightEnhancer, measure
    from app.ml.face import get_face_recognizer
    from app.ml.face_stage import FACE_TRACK_BASE, FaceStage
    from app.ml.pose_tracker import PoseTracker

    rec = get_face_recognizer()
    gallery = []
    for i, item in enumerate(a.enroll):
        path, name = item.rsplit(":", 1)
        emb = rec.embed_largest(cv2.imread(path))
        if emb is not None:
            gallery.append((i + 1, name, emb))
    rec.set_gallery(gallery)

    pose, faces = PoseTracker(), FaceStage()
    enh = LowLightEnhancer(settings.low_light_threshold, settings.low_light_threshold + 15, settings.low_light_enhance)
    cap = cv2.VideoCapture(a.video)
    native = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(native / a.fps))
    t_video, n, i = 0.0, 0, 0
    ids, face_ids, appear = set(), set(), {}
    fragments = 0
    last_seen: dict[int, int] = {}
    face_boxes, names = 0, set()
    t_pose = t_face = 0.0
    while t_video < a.seconds:
        ok, img = cap.read()
        if not ok:
            break
        i += 1
        t_video = i / native
        if i % step:
            continue
        if a.dark != 1.0:
            img = cv2.convertScaleAbs(img, alpha=a.dark, beta=0)
        b, _ = measure(img)
        det_img, _ = enh(img, b)
        t0 = time.time()
        dets = pose(det_img)
        t1 = time.time()
        extra, events = faces(det_img, dets, t_video)
        t2 = time.time()
        t_pose += t1 - t0
        t_face += t2 - t1
        n += 1
        for d in dets + extra:
            (face_ids if d.track_id >= FACE_TRACK_BASE else ids).add(d.track_id)
            if d.track_id in last_seen and n - last_seen[d.track_id] > 1:
                fragments += 1  # track disappeared and came back with the same id (re-attached)
            last_seen[d.track_id] = n
            if d.face_bbox:
                face_boxes += 1
            if d.person_name:
                names.add(d.person_name)
    print(f"video={Path(a.video).name} frames={n} analysis_fps={a.fps} runtime={pose.runtime} tracker={settings.tracker}"
          f" face={rec.model_name}")
    print(f"pose {t_pose / max(n, 1) * 1000:.0f} ms/frame, faces {t_face / max(n, 1) * 1000:.0f} ms/frame, "
          f"max throughput {n / max(t_pose + t_face, 1e-6):.1f} fps")
    print(f"body track ids={len(ids)} face-only track ids={len(face_ids)} re-attached={fragments} "
          f"face boxes={face_boxes} identities={sorted(names)}")


if __name__ == "__main__":
    main()
