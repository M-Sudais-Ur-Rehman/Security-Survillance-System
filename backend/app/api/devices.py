"""Cameras / sensor nodes: phones (push) and USB / RTSP / HTTP / file cameras (pulled by the server)."""
import asyncio
import base64
import io
import secrets
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..camera.netinfo import phone_base_url, server_info
from ..camera.sources import parse_source, probe_usb, redact, test_source
from ..db import get_db
from ..deps import get_current_user, require_role
from ..models import PULLED_KINDS, PUSHED_KINDS, Device, SensorSample, User, is_pulled
from ..camera.privacy import BLUR_MODES
from ..schemas import DeviceCreate, DeviceOut, DeviceUpdate, PrivacyIn, SourceTest, StreamConfigIn
from ..services.hub import hub
from ..services.pipeline import manager

router = APIRouter(prefix="/api/devices", tags=["devices"])
info_router = APIRouter(tags=["devices"])
KINDS = set(PUSHED_KINDS) | set(PULLED_KINDS)


def _out(d: Device) -> DeviceOut:
    out = DeviceOut.model_validate(d)
    out.kind = d.kind or "phone"
    out.source = redact(d.source) if d.source else None
    p = manager.pipelines.get(d.id)
    out.online = d.id in manager.online_ids()
    out.state = p.stats.state() if p else "offline"
    return out


def _validate_source(kind: str, source: str | None) -> None:
    if kind not in KINDS:
        raise HTTPException(400, f"kind must be one of {sorted(KINDS)}")
    if not is_pulled(kind):
        return
    if not source:
        raise HTTPException(400, "source is required for USB / RTSP / HTTP / file cameras")
    try:
        parse_source(source, kind)
    except ValueError as e:
        raise HTTPException(400, str(e))


@info_router.get("/api/server-info")
def get_server_info(request: Request, _: User = Depends(get_current_user)):
    """LAN address phones should use (the dashboard may be open on localhost)."""
    return server_info(request.headers.get("host"))


@info_router.get("/api/reid/recent")
def reid_recent(minutes: float = 30, _: User = Depends(get_current_user)):
    """People seen in the last N minutes with their global ID and where/when they were seen."""
    from ..ml.reid import get_reid
    return get_reid().recent(minutes)


@info_router.get("/api/cameras/health")
def cameras_health(_: User = Depends(get_current_user)):
    return manager.health()


@router.get("", response_model=list[DeviceOut])
def list_devices(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return [_out(d) for d in db.scalars(select(Device))]


@router.post("", response_model=DeviceOut)
async def create_device(body: DeviceCreate, db: Session = Depends(get_db), _: User = Depends(require_role("admin"))):
    """Register a camera. Phones: open the sensor link (or scan the QR code) on the phone.
    Other kinds start streaming immediately."""
    _validate_source(body.kind, body.source)
    d = Device(name=body.name, token=secrets.token_urlsafe(16), kind=body.kind,
               source=body.source if is_pulled(body.kind) else None, enabled=body.enabled)
    db.add(d)
    db.commit()
    if is_pulled(d.kind) and d.enabled:
        manager.start_pulled(d)
    # Tell every open dashboard so the new device shows up without a page reload.
    await hub.broadcast({"type": "devices_changed", "device_id": d.id, "change": "created"})
    return _out(d)


@router.patch("/{device_id}", response_model=DeviceOut)
async def update_device(device_id: int, body: DeviceUpdate, db: Session = Depends(get_db),
                  _: User = Depends(require_role("admin"))):
    d = db.get(Device, device_id)
    if not d:
        raise HTTPException(404)
    if body.name is not None:
        d.name = body.name
    if body.source is not None and is_pulled(d.kind):
        _validate_source(d.kind, body.source)
        d.source = body.source
    if body.enabled is not None:
        d.enabled = body.enabled
    db.commit()
    if is_pulled(d.kind):
        if d.enabled:
            manager.start_pulled(d)
        else:
            manager.remove(d.id)
    elif not d.enabled:
        manager.remove(d.id)
    await hub.broadcast({"type": "devices_changed", "device_id": d.id, "change": "updated"})
    return _out(d)


@router.delete("/{device_id}")
async def delete_device(device_id: int, db: Session = Depends(get_db), _: User = Depends(require_role("admin"))):
    d = db.get(Device, device_id)
    if not d:
        raise HTTPException(404)
    manager.remove(device_id)
    db.delete(d)
    db.commit()
    await hub.broadcast({"type": "devices_changed", "device_id": device_id, "change": "deleted"})
    return {"ok": True}


@router.post("/{device_id}/restart")
async def restart_device(device_id: int, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    """Reopen a pulled camera, or ask a phone to restart its camera."""
    d = db.get(Device, device_id)
    if not d:
        raise HTTPException(404)
    p = manager.pipelines.get(device_id)
    if is_pulled(d.kind):
        if p and p.source:
            p.source.restart()
        else:
            manager.start_pulled(d)
    elif p and p.conn:
        await p.send_phone({"type": "restart_camera"})
    else:
        raise HTTPException(409, "phone is not connected")
    return {"ok": True}


@router.put("/{device_id}/privacy", response_model=DeviceOut)
async def set_privacy(device_id: int, body: PrivacyIn, db: Session = Depends(get_db),
                      _: User = Depends(require_role("admin"))):
    """Privacy zones (blacked out everywhere and ignored by detectors) and face anonymisation."""
    d = db.get(Device, device_id)
    if not d:
        raise HTTPException(404)
    if body.blur_faces not in BLUR_MODES:
        raise HTTPException(400, f"blur_faces must be one of {BLUR_MODES}")
    for poly in body.masks:
        if len(poly) < 3 or any(len(pt) != 2 or not (0 <= pt[0] <= 1 and 0 <= pt[1] <= 1) for pt in poly):
            raise HTTPException(400, "each mask needs >= 3 points with normalised 0-1 coordinates")
    d.privacy_masks, d.blur_faces = body.masks, body.blur_faces
    db.commit()
    p = manager.pipelines.get(device_id)
    if p:
        p.set_privacy(body.masks, body.blur_faces)
    return _out(d)


@router.post("/{device_id}/stream-config")
async def stream_config(device_id: int, body: StreamConfigIn, _: User = Depends(require_role("operator"))):
    """Pin phone stream settings (fps / width / JPEG quality) or return to automatic adaptation."""
    p = manager.pipelines.get(device_id)
    if not p or not p.adaptive:
        raise HTTPException(409, "phone is not connected")
    if body.auto:
        p.adaptive.unpin()
        msg = p.adaptive.cfg.to_msg()
    else:
        msg = p.adaptive.pin(body.fps, body.width, body.quality)
    await p.send_phone(msg)
    return msg


@router.get("/{device_id}/health")
def device_health(device_id: int, _: User = Depends(get_current_user)):
    p = manager.pipelines.get(device_id)
    if not p:
        return {"device_id": device_id, "state": "offline"}
    return p.stats.snapshot() | {"timings_ms": {k: round(v) for k, v in p.timings.items()}, "hello": p.hello}


@router.get("/{device_id}/snapshot.jpg")
def snapshot(device_id: int, _: User = Depends(get_current_user)):
    p = manager.pipelines.get(device_id)
    if not p or not p.latest:
        raise HTTPException(404, "no frame yet")
    return Response(p.latest.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/{device_id}/link")
def phone_link(device_id: int, request: Request, db: Session = Depends(get_db), _: User = Depends(require_role("admin"))):
    d = db.get(Device, device_id)
    if not d:
        raise HTTPException(404)
    return {"url": f"{phone_base_url(request.headers.get('host'))}/sensor/?token={d.token}"}


@router.get("/{device_id}/qr.svg")
def phone_qr(device_id: int, request: Request, db: Session = Depends(get_db), _: User = Depends(require_role("admin"))):
    """QR code of the phone link: scan it with the phone camera to pair."""
    d = db.get(Device, device_id)
    if not d:
        raise HTTPException(404)
    try:
        import qrcode
        import qrcode.image.svg
    except ImportError:
        raise HTTPException(501, "pip install qrcode")
    url = f"{phone_base_url(request.headers.get('host'))}/sensor/?token={d.token}"
    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, box_size=8, border=2)
    buf = io.BytesIO()
    img.save(buf)
    return Response(buf.getvalue(), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})


@router.post("/test-source")
async def test_camera_source(body: SourceTest, _: User = Depends(require_role("admin"))):
    """Try a USB index / RTSP / HTTP URL / file before saving it: returns resolution and a preview."""
    res = await asyncio.to_thread(test_source, body.source, body.kind)
    jpeg = res.pop("jpeg", None)
    if jpeg:
        res["preview"] = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    return res


@router.get("/probe-usb")
async def probe_usb_cameras(_: User = Depends(require_role("admin"))):
    """USB webcams attached to the server (indexes that open and deliver a frame)."""
    return await asyncio.to_thread(probe_usb)


@router.get("/{device_id}/track")
def device_track(device_id: int, since: datetime | None = None, limit: int = 3600,
                 db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    """GPS trail + IMU history for the map and charts."""
    q = select(SensorSample).where(SensorSample.device_id == device_id)
    if since:
        q = q.where(SensorSample.ts >= since)
    rows = list(db.scalars(q.order_by(SensorSample.ts.desc()).limit(limit)))[::-1]
    return [{"ts": r.ts, "lat": r.lat, "lon": r.lon, "acc": r.acc_mag, "gyro": r.gyro_mag, "state": r.motion_state}
            for r in rows]
