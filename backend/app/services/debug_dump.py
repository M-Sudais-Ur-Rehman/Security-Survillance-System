"""Diagnostics capture: what the camera AI saw and decided, frame by frame.

Off unless DEBUG_DUMP_DIR is set. Then every analysed frame of every camera appends one JSON line to
<dir>/<device>.jsonl (per person: track, G-number, box, 17 keypoints, rule label, model label, shown label)
and every 5th frame is saved as a JPEG, so a reviewer can see exactly where postures, actions or person
numbers go wrong. Stops by itself after DEBUG_DUMP_SECONDS.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..config import settings
from ..ml.types import Detection

_started: float | None = None
_count: dict[int, int] = {}


def active() -> bool:
    global _started
    if not settings.debug_dump_dir:
        return False
    now = time.time()
    if _started is None:
        _started = now
    return now - _started <= settings.debug_dump_seconds


def dump(device_id: int, dets: list[Detection], events: list, jpeg: bytes, t: float) -> None:
    if not active():
        return
    folder = Path(settings.debug_dump_dir)
    folder.mkdir(parents=True, exist_ok=True)
    n = _count.get(device_id, 0)
    _count[device_id] = n + 1
    rows = []
    for d in dets:
        rows.append({
            "track": d.track_id, "gid": d.global_id, "src": d.source, "conf": round(float(d.conf), 3),
            "bbox": [round(float(v), 1) for v in d.bbox],
            "kp": None if d.keypoints is None else [[round(float(x), 1), round(float(y), 1), round(float(c), 2)]
                                                    for x, y, c in d.keypoints],
            "shown": d.action, "p": None if d.action_conf is None else round(d.action_conf, 3),
            "rule": d.rule_action, "model": d.model_action, "blur": d.blurred, "person": d.person_name, "face": d.face_score,
        })
    line = {"t": round(t, 3), "frame": n, "dets": rows,
            "events": [{"cat": e.category, "type": e.type, "track": e.track_id, "conf": round(float(e.confidence), 3)}
                       for e in events]}
    with open(folder / f"{device_id}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    if n % 5 == 0:
        (folder / f"{device_id}_{n:06d}.jpg").write_bytes(jpeg)
