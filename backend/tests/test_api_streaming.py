import json
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.camera.protocol import build_frame
from app.main import app


def _login(c):
    tok = c.post("/api/auth/login", data={"username": "admin", "password": "admin123"}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def _jpeg():
    img = np.random.randint(0, 255, (240, 320, 3), np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_phone_stream_ack_health_and_replace():
    with TestClient(app) as c:
        h = _login(c)
        dev = c.post("/api/devices", json={"name": "p1"}, headers=h).json()
        assert dev["kind"] == "phone" and dev["state"] == "offline"
        info = c.get("/api/server-info", headers=h).json()
        assert info["sensor_page"].endswith("/sensor/")
        assert c.get(f"/api/devices/{dev['id']}/qr.svg", headers=h).text.lstrip().startswith("<?xml")
        with c.websocket_connect(f"/ws/sensor?token={dev['token']}") as ws:
            cfg = ws.receive_json()
            assert cfg["type"] == "config" and cfg["max_inflight"] >= 1
            for seq in range(1, 6):
                ws.send_bytes(build_frame(_jpeg(), seq, time.time() * 1000))
                msg = ws.receive_json()
                while msg["type"] != "ack":
                    msg = ws.receive_json()
                assert msg["seq"] == seq
            ws.send_text(json.dumps({"type": "ping", "t": 1}))
            health = c.get(f"/api/devices/{dev['id']}/health", headers=h).json()
            assert health["frames_in"] == 5 and health["state"] in ("ok", "degraded")
            assert health["width"] == 320
            assert c.get(f"/api/devices/{dev['id']}/snapshot.jpg", headers=h).content[:2] == b"\xff\xd8"
            # a second connection with the same token replaces the first one
            with c.websocket_connect(f"/ws/sensor?token={dev['token']}") as ws2:
                assert ws2.receive_json()["type"] == "config"
                assert c.get("/api/devices", headers=h).json()[0]["online"]


def test_bad_token_and_source_validation():
    with TestClient(app) as c:
        h = _login(c)
        r = c.post("/api/devices", json={"name": "x", "kind": "rtsp"}, headers=h)
        assert r.status_code == 400
        r = c.post("/api/devices/test-source", json={"source": "/nonexistent.mp4"}, headers=h).json()
        assert r["ok"] is False


def test_file_camera_streams(tmp_path):
    path = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for i in range(30):
        w.write(np.full((120, 160, 3), i * 8, np.uint8))
    w.release()
    with TestClient(app) as c:
        h = _login(c)
        dev = c.post("/api/devices", json={"name": "f", "kind": "file", "source": str(path)}, headers=h).json()
        deadline = time.time() + 10
        frames = 0
        while time.time() < deadline and frames < 5:
            time.sleep(0.5)
            frames = c.get(f"/api/devices/{dev['id']}/health", headers=h).json().get("frames_in", 0)
        assert frames >= 5
        assert c.get("/api/cameras/health", headers=h).json()
        c.delete(f"/api/devices/{dev['id']}", headers=h)
