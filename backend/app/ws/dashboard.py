"""Server -> dashboard WebSocket.  wss://<laptop>:8000/ws/dashboard?token=<JWT>

Server pushes: frame | gps | imu | event | alert | device_status   (docs/ARCHITECTURE.md section 4.3)
Client sends : {"type":"subscribe","device_ids":[1,2]}   (empty/null = all devices)
               {"type":"frames","device_ids":[1,2]}      (video only for these cameras; [] = none, null = all)
               {"type":"record","device_id":1,"action":"start"|"stop"}   (operator+)
"""
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from .. import audit
from ..db import SessionLocal
from ..deps import ROLE_LEVEL, user_from_token
from ..services.hub import hub
from ..services.pipeline import manager

router = APIRouter()


@router.websocket("/ws/dashboard")
async def dashboard_ws(ws: WebSocket, token: str):
    try:
        with SessionLocal() as db:
            user = user_from_token(token, db)
    except HTTPException:
        await ws.close(code=4401)
        return
    await ws.accept()
    await hub.connect(ws)
    await ws.send_json({"type": "hello", "user": user.username, "online_devices": sorted(manager.online_ids())})
    try:
        while True:
            data = await ws.receive_json()
            if data.get("type") == "subscribe":
                hub.subscribe(ws, data.get("device_ids"))
            elif data.get("type") == "frames":
                hub.watch_frames(ws, data.get("device_ids"))
            elif data.get("type") == "record" and ROLE_LEVEL[user.role] >= ROLE_LEVEL["operator"]:
                pipe = manager.pipelines.get(int(data["device_id"]))
                if pipe:
                    audit.record(f"recording.{'start' if data.get('action') == 'start' else 'stop'}", user_id=user.id,
                                 username=user.username, method="WS", path="/ws/dashboard",
                                 detail=f"device {data['device_id']}")
                    if data.get("action") == "start":
                        pipe.recorder.start("manual")
                    else:
                        pipe.recorder.stop()
    except WebSocketDisconnect:
        pass
    finally:
        hub.disconnect(ws)
