"""Fan-out of live data to connected dashboards."""
import asyncio
import json
import logging

from fastapi import WebSocket

log = logging.getLogger(__name__)


class DashboardHub:
    def __init__(self) -> None:
        self.clients: dict[WebSocket, set[int] | None] = {}  # ws -> subscribed device ids (None = all)

    async def connect(self, ws: WebSocket) -> None:
        self.clients[ws] = None

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.pop(ws, None)

    def subscribe(self, ws: WebSocket, device_ids: list[int] | None) -> None:
        self.clients[ws] = set(device_ids) if device_ids else None

    async def broadcast(self, msg: dict, device_id: int | None = None) -> None:
        if not self.clients:
            return
        text = json.dumps(msg, default=str)
        targets = [ws for ws, subs in self.clients.items() if subs is None or device_id is None or device_id in subs]
        results = await asyncio.gather(*(ws.send_text(text) for ws in targets), return_exceptions=True)
        for ws, r in zip(targets, results):
            if isinstance(r, Exception):
                self.disconnect(ws)


hub = DashboardHub()
