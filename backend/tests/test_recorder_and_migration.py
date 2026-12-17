import sqlite3

import cv2
import numpy as np

from app.services.recorder import _Writer


def test_writer_retimes_variable_fps(tmp_path):
    jpeg = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))[1].tobytes()
    w = _Writer(tmp_path / "a.mp4", fps=10)
    t0 = 1000.0
    for i in range(20):                  # 20 frames over 4 s = 5 fps input
        w.write(jpeg, t0 + i * 0.2)
    w.close()
    assert 38 <= w.frames <= 40          # retimed to 10 fps -> ~4 s of video, not 2 s


def test_ensure_columns_adds_missing(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    import app.db as db
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE devices (id INTEGER PRIMARY KEY, name VARCHAR(64), token VARCHAR(64), last_seen DATETIME,"
                " last_lat FLOAT, last_lon FLOAT, created_at DATETIME)")
    con.commit(); con.close()
    monkeypatch.setattr(db, "engine", create_engine(f"sqlite:///{path}"))
    import app.models  # noqa: F401  (registers tables)
    added = db.ensure_columns()
    assert "devices.kind" in added and "devices.source" in added
    cols = [r[1] for r in sqlite3.connect(path).execute("PRAGMA table_info(devices)")]
    assert "enabled" in cols


def test_recorder_backlog_is_bounded_when_encoding_is_slow(monkeypatch):
    """A busy CPU must not let queued frames pile up in memory (server grew by GBs on 2026-12-17)."""
    import threading
    import time as _t
    from app.services.recorder import DeviceRecorder
    rec = DeviceRecorder(99, fps=10)
    gate = threading.Event()
    monkeypatch.setattr(rec, "push", lambda jpeg, now=None: gate.wait(5))
    for _ in range(500):
        rec.submit(b"x" * 1000)
    assert rec.pending <= rec.max_pending
    assert rec.dropped >= 500 - rec.max_pending - 1
    gate.set()
    rec.executor.shutdown(wait=True)
    assert rec.pending == 0


def test_pulled_source_frames_coalesce_when_the_loop_is_busy():
    """Reader threads hand over the newest frame only; a stalled event loop holds one frame, not thousands."""
    import asyncio
    import numpy as np
    from app.services.pipeline import DevicePipeline
    calls = []

    class FakeLoop:
        def call_soon_threadsafe(self, fn, *a):
            calls.append((fn, a))

    p = DevicePipeline.__new__(DevicePipeline)
    import threading
    p._handoff, p._handoff_scheduled, p._handoff_lock = None, False, threading.Lock()
    p.loop = FakeLoop()
    got = []
    p.on_frame = lambda jpeg, a, b, img: got.append(jpeg)
    for i in range(1000):
        p.on_frame_threadsafe(np.zeros((2, 2, 3), np.uint8), bytes([i % 256]), 0.0)
    assert len(calls) == 1
    calls[0][0]()
    assert got == [bytes([999 % 256])]


def test_writer_saves_poster_and_old_clips_get_one(tmp_path):
    from app.services.recorder import ensure_thumb, thumb_path
    img = np.zeros((480, 640, 3), np.uint8)
    img[100:300, 200:400] = (0, 200, 0)
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    w = _Writer(tmp_path / "a.mp4", fps=10)
    for i in range(20):
        w.write(jpeg, 1000.0 + i * 0.1)
    w.close()
    poster = thumb_path(tmp_path / "a.mp4")
    assert poster.exists()
    assert cv2.imread(str(poster)).shape[1] == 320  # small: the list loads 30 of these
    with open(tmp_path / "a.mp4", "rb") as f:  # faststart: the index comes before the video data
        head = f.read(4096)
    assert head.find(b"moov") != -1 and (head.find(b"mdat") == -1 or head.find(b"moov") < head.find(b"mdat"))
    poster.unlink()
    assert ensure_thumb(tmp_path / "a.mp4") == poster and poster.exists()  # made once for an old clip
    assert ensure_thumb(tmp_path / "missing.mp4") is None


def test_recordings_api_pages_and_counts(tmp_path):
    from datetime import datetime, timedelta, timezone
    from fastapi.testclient import TestClient
    from app.db import SessionLocal
    from app.main import app
    from app.models import Device, Recording
    with TestClient(app) as c:
        tok = c.post("/api/auth/login", data={"username": "admin", "password": "admin123"}).json()["access_token"]
        h = {"Authorization": f"Bearer {tok}"}
        with SessionLocal() as db:
            dev = Device(name="rec-test", kind="file", token="rec-test-token", enabled=False)
            db.add(dev); db.commit()
            t0 = datetime.now(timezone.utc)
            for i in range(35):
                db.add(Recording(device_id=dev.id, started_at=t0 - timedelta(minutes=i), ended_at=t0,
                                 path=str(tmp_path / f"{i}.mp4"), trigger="event", frames=100))
            db.commit()
            dev_id = dev.id
        page1 = c.get(f"/api/recordings?device_id={dev_id}&limit=30&offset=0", headers=h).json()
        page2 = c.get(f"/api/recordings?device_id={dev_id}&limit=30&offset=30", headers=h).json()
        assert len(page1) == 30 and len(page2) == 5 and not {r["id"] for r in page1} & {r["id"] for r in page2}
        assert c.get(f"/api/recordings/count?device_id={dev_id}", headers=h).json()["count"] == 35
        assert c.get(f"/api/recordings/{page2[0]['id']}", headers=h).json()["id"] == page2[0]["id"]
        assert c.get(f"/api/recordings/{page2[0]['id']}/thumb", headers=h).status_code == 404  # no file
