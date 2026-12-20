"""Fan-out of live data to connected dashboards.

Each dashboard client gets its own sender task, so one slow client (weak Wi-Fi, background tab)
can never stall the cameras or the other dashboards:
  * video frames are "latest wins": per client and camera only the newest unsent frame is kept,
  * everything else (events, alerts, health, GPS) goes through a bounded queue; when it is full the
    oldest non-critical message is dropped (alerts are never dropped),
  * a client that cannot accept a message for SEND_TIMEOUT seconds is disconnected.
"""
import asyncio
import base64
import contextlib
import json
import logging
import time
from collections import deque

from fastapi import WebSocket

log = logging.getLogger(__name__)
QUEUE_MAX = 500
SEND_TIMEOUT = 10.0
CRITICAL = {"alert", "device_status"}
META_INTERVAL = 0.5  # seconds between frame_meta messages per camera


class _Client:
    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.subs: set[int] | None = None  # None = all devices
        # Cameras whose video this client is showing right now (None = all, for older clients). Only video
        # frames are filtered by this: events, GPS and IMU still follow `subs`.
        self.frame_subs: set[int] | None = None
        self.frames: dict[int, str] = {}   # device_id -> newest unsent frame JSON
        self.queue: deque[tuple[str, str]] = deque()  # (type, json)
        self.wake = asyncio.Event()
        self.task: asyncio.Task | None = None
        self.sent_frames = 0
        self.dropped_frames = 0

    def wants(self, device_id: int | None) -> bool:
        return self.subs is None or device_id is None or device_id in self.subs

    def wants_frame(self, device_id: int | None) -> bool:
        return self.frame_subs is None or device_id in self.frame_subs

    def put(self, kind: str, text: str, device_id: int | None) -> None:
        if kind == "frame" and device_id is not None:
            if device_id in self.frames:
                self.dropped_frames += 1
            self.frames[device_id] = text
        else:
            if len(self.queue) >= QUEUE_MAX:
                for i, (k, _) in enumerate(self.queue):
                    if k not in CRITICAL:
                        del self.queue[i]
                        break
                else:
                    self.queue.popleft()
            self.queue.append((kind, text))
        self.wake.set()


class DashboardHub:
    def __init__(self) -> None:
        self.clients: dict[WebSocket, _Client] = {}
        self._meta_t: dict[int, float] = {}

    async def connect(self, ws: WebSocket) -> None:
        c = _Client(ws)
        self.clients[ws] = c
        c.task = asyncio.create_task(self._sender(c))

    def disconnect(self, ws: WebSocket) -> None:
        c = self.clients.pop(ws, None)
        if c and c.task and c.task is not asyncio.current_task():
            c.task.cancel()

    def subscribe(self, ws: WebSocket, device_ids: list[int] | None) -> None:
        c = self.clients.get(ws)
        if c:
            c.subs = set(device_ids) if device_ids else None

    def watch_frames(self, ws: WebSocket, device_ids: list[int] | None) -> None:
        """Video frames only for these cameras ([] = none, e.g. a page without video or a background tab)."""
        c = self.clients.get(ws)
        if c:
            c.frame_subs = None if device_ids is None else {int(i) for i in device_ids}
            for d in [d for d in c.frames if not c.wants_frame(d)]:
                del c.frames[d]

    def publish_frame(self, msg: dict, jpeg: bytes, device_id: int) -> None:
        """A camera frame: the picture goes only to dashboards showing this camera; the others get a
        small `frame_meta` (people, actions, recording) at most twice a second for counters and badges."""
        watchers, others = [], []
        for c in self.clients.values():
            if c.wants(device_id):
                (watchers if c.wants_frame(device_id) else others).append(c)
        if watchers:
            text = json.dumps({**msg, "type": "frame", "jpeg": base64.b64encode(jpeg).decode()}, default=str)
            for c in watchers:
                c.put("frame", text, device_id)
        now = time.monotonic()
        if others and now - self._meta_t.get(device_id, 0.0) >= META_INTERVAL:
            self._meta_t[device_id] = now
            text = json.dumps({**msg, "type": "frame_meta"}, default=str)
            for c in others:
                c.put("frame_meta", text, device_id)

    async def broadcast(self, msg: dict, device_id: int | None = None) -> None:
        self.publish(msg, device_id)

    def publish(self, msg: dict, device_id: int | None = None) -> None:
        """Non-blocking, callable from sync code on the event loop thread."""
        if not self.clients:
            return
        kind = msg.get("type", "")
        targets = [c for c in self.clients.values()
                   if c.wants(device_id) and (kind != "frame" or c.wants_frame(device_id))]
        if not targets:
            return  # nobody is watching: skip the JSON encoding of the frame
        text = json.dumps(msg, default=str)
        for c in targets:
            c.put(kind, text, device_id)

    async def _sender(self, c: _Client) -> None:
        try:
            while True:
                await c.wake.wait()
                c.wake.clear()
                while c.queue or c.frames:
                    if c.queue:
                        _, text = c.queue.popleft()
                    else:
                        _, text = c.frames.popitem()
                        c.sent_frames += 1
                    await asyncio.wait_for(c.ws.send_text(text), SEND_TIMEOUT)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # timeout or socket closed
            log.info("dashboard client dropped: %s", type(e).__name__)
            self.clients.pop(c.ws, None)
            with contextlib.suppress(Exception):
                await c.ws.close()


hub = DashboardHub()
