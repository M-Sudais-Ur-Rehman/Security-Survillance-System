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
