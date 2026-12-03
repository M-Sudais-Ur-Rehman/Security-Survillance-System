"""GPS / wearable / fusion REST API (docs/SENSORS.md).

  GET    /api/sensors/state                   live state of every online node (GPS, activity, links)
  GET    /api/sensors/{id}/state              one node
  PATCH  /api/sensors/devices/{id}            role, kind, wearer (person_id), patrol route
  GET    /api/sensors/{id}/track              GPS trail + speed + activity history (1 Hz)
  GET    /api/sensors/fusion/links            current wearable <-> camera-track links
  POST   /api/sensors/fusion/links            manual link / unlink
  POST   /api/sensors/{id}/label              save a labelled window of a live wearable as training data
  POST   /api/sensors/feedback/{event_id}     operator verdict on an IMU event -> training data
  GET    /api/sensors/dataset                 labelled recordings + per-label totals
  DELETE /api/sensors/dataset/{rec_id}
  GET    /api/sensors/models                  HAR model + ONNX Runtime providers
  POST   /api/sensors/models/reload           pick up a newly trained model
  GET/POST/PUT/DELETE /api/routes             patrol routes (polyline + corridor)
"""
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import get_current_user, require_role
from ..ml import har, runtime
from ..ml.imu_signal import LABELS
from ..models import PUSHED_KINDS, Device, Event, ImuRecording, Person, Route, SensorSample, User, is_pulled
from ..schemas import (DeviceOut, DeviceSensorConfig, FeedbackIn, FusionLinkIn, ImuRecordingOut, LabelIn, RouteIn,
                       RouteOut)
from ..services.fusion import fusion
from ..services.hub import hub
from ..services.pipeline import manager
from ..services.wearable import DATA_LABELS, ROLES, bump_config, save_recording

router = APIRouter(tags=["sensors"])


def _node(device_id: int):
    pipe = manager.pipelines.get(device_id)
    if not pipe:
        raise HTTPException(409, "Device is not online")
    return pipe.sensors


# ---------- live state ----------
@router.get("/api/sensors/state")
def sensors_state(_: User = Depends(get_current_user)):
    return {"devices": [p.sensors.state() for p in manager.pipelines.values()], "links": fusion.links_json()}


@router.get("/api/sensors/{device_id}/state")
def sensor_state(device_id: int, _: User = Depends(get_current_user)):
    return _node(device_id).state()


@router.patch("/api/sensors/devices/{device_id}", response_model=DeviceOut)
def configure_device(device_id: int, body: DeviceSensorConfig, db: Session = Depends(get_db),
                     _: User = Depends(require_role("operator"))):
    d = db.get(Device, device_id)
    if not d:
        raise HTTPException(404)
    fields = body.model_fields_set
    if "role" in fields:
        if body.role not in ROLES:
            raise HTTPException(422, f"role must be one of {sorted(ROLES)}")
        d.role = body.role
    if "kind" in fields and body.kind:
        if body.kind not in PUSHED_KINDS or is_pulled(d.kind):
            raise HTTPException(422, f"kind must be one of {list(PUSHED_KINDS)} (USB/RTSP cameras: use /api/devices)")
        d.kind = body.kind
    if "name" in fields and body.name:
        d.name = body.name
    if "person_id" in fields:
        if body.person_id is not None and not db.get(Person, body.person_id):
            raise HTTPException(404, "person not found")
        d.person_id = body.person_id
    if "route_id" in fields:
        if body.route_id is not None and not db.get(Route, body.route_id):
            raise HTTPException(404, "route not found")
        d.route_id = body.route_id
    db.commit()
    pipe = manager.pipelines.get(device_id)
    if pipe:
        pipe.sensors._load_device()
        pipe.sensors._register_fusion()
    bump_config()
    out = DeviceOut.model_validate(d)
    out.online = device_id in manager.online_ids()
    return out


@router.get("/api/sensors/{device_id}/track")
def sensor_track(device_id: int, since: datetime | None = None, until: datetime | None = None, limit: int = 3600,
                 db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    q = select(SensorSample).where(SensorSample.device_id == device_id)
    if since:
        q = q.where(SensorSample.ts >= since)
    if until:
        q = q.where(SensorSample.ts <= until)
    rows = list(db.scalars(q.order_by(SensorSample.ts.desc()).limit(min(limit, 86400))))[::-1]
    return [{"ts": r.ts, "lat": r.lat, "lon": r.lon, "accuracy": r.accuracy, "speed": r.speed, "heading": r.heading,
             "acc": r.acc_mag, "gyro": r.gyro_mag, "activity": r.motion_state, "steps": r.steps} for r in rows]


# ---------- fusion ----------
@router.get("/api/sensors/fusion/links")
def fusion_links(_: User = Depends(get_current_user)):
    return fusion.links_json()


@router.post("/api/sensors/fusion/links")
async def set_fusion_link(body: FusionLinkIn, _: User = Depends(require_role("operator"))):
    if body.wearable_id not in fusion.wearables:
        raise HTTPException(409, "Wearable is not online")
    old = fusion.links.get(body.wearable_id)
    fusion.set_manual_link(body.wearable_id, body.camera_id, body.track_id)
    if body.camera_id is None and old:
        await hub.broadcast(old.to_msg(linked=False))
    return {"ok": True, "links": fusion.links_json()}


# ---------- training data (human in the loop) ----------
@router.post("/api/sensors/{device_id}/label", response_model=ImuRecordingOut)
def label_window(device_id: int, body: LabelIn, user: User = Depends(require_role("operator"))):
    if body.label not in DATA_LABELS:
        raise HTTPException(422, f"label must be one of {sorted(DATA_LABELS)}")
    node = _node(device_id)
    off = node.offset
    rec = save_recording(device_id, node.imu, body.label, body.start - off, body.end - off, "operator", user_id=user.id)
    if not rec:
        raise HTTPException(404, "No wearable signal in that time window (only the last 10 minutes are kept)")
    return rec


@router.post("/api/sensors/feedback/{event_id}", response_model=ImuRecordingOut | None)
def event_feedback(event_id: int, body: FeedbackIn, db: Session = Depends(get_db),
                   user: User = Depends(require_role("operator"))):
    """Correct / incorrect verdict on an IMU or fusion event. Saves +-4 s of signal around it as a
    labelled example (true falls as "fall", false alarms under the given activity or "other")."""
    ev = db.get(Event, event_id)
    if not ev:
        raise HTTPException(404)
    ev.data = {**(ev.data or {}), "feedback": {"correct": body.correct, "label": body.label, "by": user.username}}
    db.commit()
    wid = ev.device_id if ev.category == "imu" else (ev.data or {}).get("wearable_id")
    if wid is None or wid not in manager.pipelines:
        return None  # verdict stored on the event; the raw signal is no longer available
    node = manager.pipelines[wid].sensors
    t_dev = (ev.data or {}).get("t_impact")
    if t_dev is None:
        t_dev = ev.ts.timestamp() - node.offset
    if body.correct:
        label = "fall" if ev.type in ("fall", "fall_confirmed") else (body.label or ev.type)
    else:
        label = body.label or "other"
    if label not in DATA_LABELS:
        raise HTTPException(422, f"label must be one of {sorted(DATA_LABELS)}")
    return save_recording(wid, node.imu, label, t_dev - 4.0, t_dev + 4.0, "feedback", event_id=event_id, user_id=user.id)


@router.get("/api/sensors/dataset")
def dataset(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    totals = db.execute(select(ImuRecording.label, func.count(), func.sum(ImuRecording.seconds))
                        .group_by(ImuRecording.label)).all()
    recent = list(db.scalars(select(ImuRecording).order_by(ImuRecording.started_at.desc()).limit(200)))
    return {"labels": sorted(DATA_LABELS),
            "totals": [{"label": lbl, "recordings": n, "seconds": round(sec or 0, 1)} for lbl, n, sec in totals],
            "recordings": [ImuRecordingOut.model_validate(r).model_dump() for r in recent],
            "folder": str(settings.imu_dataset_dir)}


@router.delete("/api/sensors/dataset/{rec_id}")
def delete_recording(rec_id: int, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    r = db.get(ImuRecording, rec_id)
    if r:
        Path(r.path).unlink(missing_ok=True)
        db.delete(r)
        db.commit()
    return {"ok": True}


# ---------- models ----------
@router.get("/api/sensors/models")
def models_info(_: User = Depends(get_current_user)):
    m = har.load_har_backend(settings.models_dir, settings.ml_device)
    return {"har": {"backend": "onnx" if m else "heuristic", "labels": LABELS,
                    "meta": getattr(m, "meta", None), "path": str(settings.models_dir / "har" / "har_tcn.onnx")},
            "onnxruntime_providers": runtime.available_providers(), "ml_device": settings.ml_device}


@router.post("/api/sensors/models/reload")
def reload_models(_: User = Depends(require_role("admin"))):
    har.reset_har_backend()
    m = har.load_har_backend(settings.models_dir, settings.ml_device)
    for p in manager.pipelines.values():
        p.sensors.imu.model = m
    return {"backend": "onnx" if m else "heuristic"}


# ---------- routes ----------
@router.get("/api/routes", response_model=list[RouteOut])
def list_routes(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return list(db.scalars(select(Route)))


@router.post("/api/routes", response_model=RouteOut)
def create_route(body: RouteIn, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    if len(body.polyline) < 2:
        raise HTTPException(422, "a route needs at least 2 points")
    r = Route(**body.model_dump())
    db.add(r)
    db.commit()
    bump_config()
    return r


@router.put("/api/routes/{route_id}", response_model=RouteOut)
def update_route(route_id: int, body: RouteIn, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    r = db.get(Route, route_id)
    if not r:
        raise HTTPException(404)
    for k, v in body.model_dump().items():
        setattr(r, k, v)
    db.commit()
    bump_config()
    return r


@router.delete("/api/routes/{route_id}")
def delete_route(route_id: int, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    r = db.get(Route, route_id)
    if r:
        for d in db.scalars(select(Device).where(Device.route_id == route_id)):
            d.route_id = None
        db.delete(r)
        db.commit()
        bump_config()
    return {"ok": True}
