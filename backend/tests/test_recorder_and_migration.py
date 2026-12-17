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
