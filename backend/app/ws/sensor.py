"""Phone -> server WebSocket.  wss://<laptop>:8000/ws/sensor?token=<device token>

Binary messages : one camera frame each, "SSF1" header (seq + capture time) + JPEG
                  (app/camera/protocol.py). A bare JPEG is still accepted.
Text messages   : JSON, see docs/ARCHITECTURE.md section 4.2 and docs/CAMERA.md:
  {"type":"hello","ua":"...","camera":{"w":1280,"h":720,"facing":"environment","label":".."},"proto":2}
  {"type":"gps","lat":..,"lon":..,"accuracy":..,"speed":..,"heading":..,"t":ms}
  {"type":"imu","samples":[{"t":ms,"ax":..,"ay":..,"az":..,"gx":..,"gy":..,"gz":..}, ...]}
  {"type":"ping","t":ms,"stats":{"sent_fps":..,"inflight":..,"blocked":0..1,"encode_ms":..}}
  {"type":"spong","t":<server ms echoed>,"pt":<phone ms>}
  {"type":"camera_error","error":"..."}
  {"type":"sos"} | {"type":"fall_ok","event_id":..} | {"type":"label","label":"walking"|null}
  {"type":"battery","level":0..1,"charging":bool}  {"type":"visibility",..}  (wearables, docs/SENSORS.md)
  hello may also carry "role" (camera | wearable | both) and "kind" (phone | esp32 | simulator).
Server -> phone :
  {"type":"config","fps":8,"quality":0.65,"width":640,"max_inflight":3}   (adaptive, any time)
  {"type":"ack","seq":n}            after every binary frame (flow control)
  {"type":"pong","t":ms}            answer to ping (phone-side RTT)
  {"type":"sping","t":server_ms}    every 2 s (server-side RTT + clock offset)
  {"type":"fall_check","event_id":..,"seconds":30} | {"type":"activity",...} | {"type":"label_ack",...}
  close 4401 = bad token, 4409 = replaced by a newer connection of the same device

Reliability rules
* One live connection per device: a reconnecting phone replaces its stale half-open socket.
* Dead-link detection: no message for IDLE_TIMEOUT seconds -> close (phone reconnects).
* The pipeline survives disconnects for STREAM_GRACE_SECONDS (tracks, identities, recordings).
"""
import asyncio
import contextlib
import json
import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from ..camera.protocol import BadFrame, parse_frame
from ..db import SessionLocal
from ..models import Device
from ..services.hub import hub
from ..services.pipeline import manager, mark_seen

router = APIRouter()
log = logging.getLogger(__name__)
IDLE_TIMEOUT = 15.0
SPING_EVERY = 2.0


@router.websocket("/ws/sensor")
async def sensor_ws(ws: WebSocket, token: str):
    with SessionLocal() as db:
        device = db.scalar(select(Device).where(Device.token == token))
    if not device or not device.enabled:
        await ws.close(code=4401)
        return
    await ws.accept()
    pipe = manager.get_or_create(device)
    old = pipe.conn
    pipe.conn = ws
    from ..services.identities import note_connection
    note_connection(device.id, device.name, ws.client.host if ws.client else None, old is not None)
    if old is not None:  # same phone reconnected (or opened twice): drop the stale socket
        log.info("Device %s: replacing previous connection", device.id)
        with contextlib.suppress(Exception):
            await old.close(code=4409)
    pipe.attach(pipe.send_phone)  # wearable feedback (fall check, activity) goes to the current connection
    pipe.stats.on_connect()
    mark_seen(device.id)
    await hub.broadcast({"type": "device_status", "device_id": device.id, "name": device.name, "online": True})
    if pipe.adaptive:
        await ws.send_json(pipe.adaptive.cfg.to_msg())
    log.info("Device %s (%s) connected", device.id, device.name)

    async def pinger() -> None:
        with contextlib.suppress(Exception):
            while True:
                await asyncio.sleep(SPING_EVERY)
                await ws.send_json({"type": "sping", "t": time.time() * 1000})

    ping_task = asyncio.create_task(pinger())
    last_seen_mark = time.time()
    reason = None
    try:
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive(), IDLE_TIMEOUT)
            except asyncio.TimeoutError:
                reason = "idle timeout"
                break
            if msg["type"] == "websocket.disconnect":
                break
            if pipe.conn is not ws:  # replaced by a newer connection
                reason = "replaced"
                break
            data = msg.get("bytes")
            if data:
                try:
                    pkt = parse_frame(data)
                except BadFrame as e:
                    pipe.stats.decode_errors += 1
                    log.debug("device %s: %s", device.id, e)
                    continue
                pipe.on_frame(pkt.jpeg, pkt.t_capture_ms, pkt.seq)
                if pkt.seq is not None:
                    await ws.send_text(f'{{"type":"ack","seq":{pkt.seq}}}')
                continue
            try:
                data = json.loads(msg.get("text") or "{}")
            except json.JSONDecodeError:
                continue
            kind = data.get("type")
            if kind == "gps":
                await pipe.on_gps(data)
            elif kind == "imu":
                await pipe.on_imu(data)
            elif kind == "ping":
                await ws.send_json({"type": "pong", "t": data.get("t")})
                st = data.get("stats") or {}
                pipe.phone_lag = float(st.get("blocked") or 0.0)
                if time.time() - last_seen_mark > 10:
                    last_seen_mark = time.time()
                    mark_seen(device.id)
            elif kind == "spong":
                pipe.stats.on_pong(float(data.get("t") or 0), data.get("pt"))
            elif kind == "hello":
                log.info("Device %s hello: %s", device.id, {k: v for k, v in data.items() if k != "ua"})
                pipe.hello = data
                await pipe.on_message(kind, data)
            elif kind == "camera_error":
                pipe.stats.last_error = str(data.get("error"))[:200]
                log.warning("Device %s camera error: %s", device.id, pipe.stats.last_error)
            elif kind:  # sos, fall_ok, label, battery, visibility, sensor_error
                await pipe.on_message(kind, data)
    except WebSocketDisconnect:
        pass
    except RuntimeError as e:  # socket already closed underneath us
        reason = str(e)
    finally:
        ping_task.cancel()
        if pipe.conn is ws:  # only the current connection tears down state
            pipe.conn = None
            pipe.stats.on_disconnect(reason)
            manager.release(device.id)
            mark_seen(device.id)
            await hub.broadcast({"type": "device_status", "device_id": device.id, "name": device.name, "online": False})
            with contextlib.suppress(Exception):
                await ws.close()
        log.info("Device %s disconnected (%s)", device.id, reason or "closed")
