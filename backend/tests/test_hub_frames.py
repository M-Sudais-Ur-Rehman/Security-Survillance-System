"""Dashboard hub: video frames go only to dashboards showing that camera; the rest get small frame_meta."""
import asyncio
import json

from app.services import hub as hub_mod
from app.services.hub import DashboardHub


class FakeWS:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))

    async def close(self) -> None:
        pass


def _types(ws: FakeWS) -> list[str]:
    return [m["type"] for m in ws.sent]


def test_frames_follow_watch_list(monkeypatch):
    async def run():
        h = DashboardHub()
        legacy, watcher, idle = FakeWS(), FakeWS(), FakeWS()
        for ws in (legacy, watcher, idle):
            await h.connect(ws)
        h.watch_frames(watcher, [1])
        h.watch_frames(idle, [])
        meta = {"device_id": 1, "detections": [{"action": "walking"}], "recording": False, "latency_ms": 5, "fps": 8.0}
        h.publish_frame(meta, b"\xff\xd8jpeg", 1)
        h.publish_frame({**meta, "device_id": 2}, b"\xff\xd8jpeg", 2)
        h.publish({"type": "gps", "device_id": 2, "lat": 1, "lon": 2}, 2)
        await asyncio.sleep(0.05)
        return legacy, watcher, idle

    legacy, watcher, idle = asyncio.run(run())
    # old clients that never sent "frames" keep getting every camera
    assert _types(legacy).count("frame") == 2
    # the watcher gets camera 1's picture and only counters for camera 2
    assert [m["device_id"] for m in watcher.sent if m["type"] == "frame"] == [1]
    assert next(m for m in watcher.sent if m["type"] == "frame")["jpeg"]
    assert [m["device_id"] for m in watcher.sent if m["type"] == "frame_meta"] == [2]
    # a page without video gets no pictures, but still counters and sensor data
    assert "frame" not in _types(idle)
    assert _types(idle).count("frame_meta") == 2 and "gps" in _types(idle)
    assert all("jpeg" not in m for m in idle.sent)


def test_frame_meta_is_rate_limited():
    async def run():
        h = DashboardHub()
        ws = FakeWS()
        await h.connect(ws)
        h.watch_frames(ws, [])
        for _ in range(10):
            h.publish_frame({"device_id": 3, "detections": []}, b"x", 3)
        await asyncio.sleep(0.05)
        return ws

    ws = asyncio.run(run())
    assert _types(ws).count("frame_meta") == 1
    assert hub_mod.META_INTERVAL > 0
