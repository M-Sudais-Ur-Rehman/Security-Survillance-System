import secrets
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import get_current_user, require_role
from ..models import Device, SensorSample, User
from ..schemas import DeviceCreate, DeviceOut
from ..services.hub import hub
from ..services.pipeline import manager

router = APIRouter(prefix="/api/devices", tags=["devices"])


def _out(d: Device) -> DeviceOut:
    out = DeviceOut.model_validate(d)
    out.online = d.id in manager.online_ids()
    return out


@router.get("", response_model=list[DeviceOut])
def list_devices(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return [_out(d) for d in db.scalars(select(Device))]


@router.post("", response_model=DeviceOut)
def create_device(body: DeviceCreate, bg: BackgroundTasks, db: Session = Depends(get_db),
                  _: User = Depends(require_role("admin"))):
    """Register a phone. Open https://<laptop-ip>:8000/sensor/?token=<token> on the phone."""
    d = Device(name=body.name, token=secrets.token_urlsafe(16))
    db.add(d)
    db.commit()
    # Tell every open dashboard so the new device shows up without a page reload.
    bg.add_task(hub.broadcast, {"type": "devices_changed", "device_id": d.id, "change": "created"})
    return _out(d)


@router.delete("/{device_id}")
def delete_device(device_id: int, bg: BackgroundTasks, db: Session = Depends(get_db),
                  _: User = Depends(require_role("admin"))):
    d = db.get(Device, device_id)
    if not d:
        raise HTTPException(404)
    manager.remove(device_id)
    db.delete(d)
    db.commit()
    bg.add_task(hub.broadcast, {"type": "devices_changed", "device_id": device_id, "change": "deleted"})
    return {"ok": True}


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
