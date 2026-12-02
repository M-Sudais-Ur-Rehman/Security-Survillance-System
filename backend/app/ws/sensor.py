"""Phone -> server WebSocket.  wss://<laptop>:8000/ws/sensor?token=<device token>

Binary messages : one JPEG camera frame each.
Text messages   : JSON, see docs/ARCHITECTURE.md section 4.2:
  {"type":"hello","ua":"...","camera":{"w":640,"h":480},"fps":5}
  {"type":"gps","lat":..,"lon":..,"accuracy":..,"speed":..,"heading":..,"t":ms}
  {"type":"imu","samples":[{"t":ms,"ax":..,"ay":..,"az":..,"gx":..,"gy":..,"gz":..}, ...]}
  {"type":"ping","t":ms}
  {"type":"sos"} | {"type":"fall_ok","event_id":..} | {"type":"label","label":"walking"|null}
  {"type":"battery","level":0..1,"charging":bool}               (docs/SENSORS.md)
Server -> phone : {"type":"config","fps":5,"quality":0.6,"width":640} | {"type":"pong","t":ms}
                  {"type":"fall_check","event_id":..,"seconds":30} | {"type":"activity",...} | {"type":"label_ack",...}
"""
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from ..db import SessionLocal
from ..models import Device
from ..services.hub import hub
from ..services.pipeline import manager, mark_seen

router = APIRouter()
log = logging.getLogger(__name__)


@router.websocket("/ws/sensor")
async def sensor_ws(ws: WebSocket, token: str):
    with SessionLocal() as db:
        device = db.scalar(select(Device).where(Device.token == token))
    if not device:
        await ws.close(code=4401)
        return
    await ws.accept()
    pipe = manager.get_or_create(device)
    pipe.attach(ws.send_json)
    mark_seen(device.id)
    await hub.broadcast({"type": "device_status", "device_id": device.id, "name": device.name, "online": True})
    await ws.send_json({"type": "config", "fps": 8, "quality": 0.6, "width": 640})
    log.info("Device %s (%s) connected", device.id, device.name)
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                pipe.on_frame(msg["bytes"])
                continue
            data = json.loads(msg.get("text") or "{}")
            kind = data.get("type")
            if kind == "gps":
                await pipe.on_gps(data)
            elif kind == "imu":
                await pipe.on_imu(data)
            elif kind == "ping":
                await ws.send_json({"type": "pong", "t": data.get("t")})
                mark_seen(device.id)
            elif kind == "hello":
                log.info("Device %s hello: %s", device.id, data)
                await pipe.on_message(kind, data)
            elif kind:
                await pipe.on_message(kind, data)  # sos, fall_ok, label, battery
    except WebSocketDisconnect:
        pass
    finally:
        manager.remove(device.id)
        mark_seen(device.id)
        await hub.broadcast({"type": "device_status", "device_id": device.id, "name": device.name, "online": False})
        log.info("Device %s disconnected", device.id)
