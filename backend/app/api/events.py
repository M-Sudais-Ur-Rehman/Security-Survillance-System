from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import get_current_user, require_role
from ..models import AlertRule, Event, Geofence, User
from ..schemas import AlertRuleIn, AlertRuleOut, AlertRulePatch, EventOut, GeofenceIn, GeofenceOut
from ..services.events import get_event_service
from ..services.hub import hub
from ..services.wearable import bump_config

router = APIRouter(prefix="/api", tags=["events"])


@router.get("/events", response_model=list[EventOut])
def search_events(device_id: int | None = None, category: str | None = None, type: str | None = None,
                  person_id: int | None = None, alert: bool | None = None, unacknowledged: bool = False,
                  since: datetime | None = None, until: datetime | None = None, limit: int = 200,
                  reviewable: bool = False, case_status: str | None = None, assigned_to: int | None = None,
                  min_severity: str | None = None,
                  db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    q = select(Event)
    if case_status:  # comma list, e.g. "new,acknowledged,investigating" (rows from before the workflow count as new)
        wanted = [x for x in case_status.split(",") if x]
        legacy = Event.case_status.is_(None) | (Event.case_status == "new")
        conds = [Event.case_status.in_([w for w in wanted if w not in ("new", "acknowledged")])]
        if "new" in wanted:
            conds.append(legacy & Event.acknowledged_at.is_(None))
        if "acknowledged" in wanted:  # acked before the case workflow existed still reads as acknowledged
            conds.append((Event.case_status == "acknowledged") | (legacy & Event.acknowledged_at.is_not(None)))
        q = q.where(or_(*conds))
    if assigned_to is not None:
        q = q.where(Event.assigned_to == (assigned_to or None)) if assigned_to else q.where(Event.assigned_to.is_(None))
    if min_severity in ("low", "medium", "high", "critical"):
        q = q.where(Event.severity.in_(["low", "medium", "high", "critical"][["low", "medium", "high", "critical"].index(min_severity):]))
    if device_id is not None:
        q = q.where(Event.device_id == device_id)
    if category:
        q = q.where(Event.category == category)
    if type:
        q = q.where(Event.type == type)
    if person_id is not None:
        q = q.where(Event.person_id == person_id)
    if alert is not None:
        q = q.where(Event.alert.is_(alert))
    if unacknowledged:
        q = q.where(Event.acknowledged_at.is_(None))
    if reviewable:  # has a keypoint window that no operator has confirmed / corrected yet
        q = q.where(Event.data["window_file"].as_string().is_not(None), Event.data["feedback"].as_string().is_(None))
    if since:
        q = q.where(Event.ts >= since)
    if until:
        q = q.where(Event.ts <= until)
    return list(db.scalars(q.order_by(Event.ts.desc()).limit(min(limit, 1000))))


@router.post("/events/{event_id}/ack", response_model=EventOut)
def acknowledge(event_id: int, bg: BackgroundTasks, db: Session = Depends(get_db),
                user: User = Depends(require_role("operator"))):
    ev = db.get(Event, event_id)
    if not ev:
        raise HTTPException(404)
    if ev.acknowledged_at is None:
        from .cases import _ack
        _ack(db, ev, user)
        db.commit()
        # Other operators' dashboards clear the alert too.
        bg.add_task(hub.broadcast, {"type": "event_ack", "event_id": ev.id, "acknowledged_at": ev.acknowledged_at.isoformat(),
                                    "by": user.username})
    return ev


@router.get("/events/{event_id}/snapshot")
def snapshot(event_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    ev = db.get(Event, event_id)
    if not ev or not ev.snapshot_path:
        raise HTTPException(404)
    return FileResponse(ev.snapshot_path, media_type="image/jpeg")


# ----- alert rules (what counts as an alert: specific person / action / anomaly / geofence) -----
@router.get("/rules", response_model=list[AlertRuleOut])
def list_rules(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return list(db.scalars(select(AlertRule)))


@router.post("/rules", response_model=AlertRuleOut)
def create_rule(body: AlertRuleIn, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    r = AlertRule(**body.model_dump())
    db.add(r)
    db.commit()
    get_event_service().reload_rules()
    return r


@router.patch("/rules/{rule_id}", response_model=AlertRuleOut)
def update_rule(rule_id: int, body: AlertRulePatch, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    r = db.get(AlertRule, rule_id)
    if not r:
        raise HTTPException(404)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(r, k, v)
    db.commit()
    get_event_service().reload_rules()
    return r


@router.delete("/rules/{rule_id}")
def delete_rule(rule_id: int, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    r = db.get(AlertRule, rule_id)
    if r:
        db.delete(r)
        db.commit()
    get_event_service().reload_rules()
    return {"ok": True}


# ----- geofences -----
@router.get("/geofences", response_model=list[GeofenceOut])
def list_geofences(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return list(db.scalars(select(Geofence)))


@router.post("/geofences", response_model=GeofenceOut)
def create_geofence(body: GeofenceIn, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    g = Geofence(**body.model_dump())
    db.add(g)
    db.commit()
    bump_config()
    return g


@router.put("/geofences/{gid}", response_model=GeofenceOut)
def update_geofence(gid: int, body: GeofenceIn, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    g = db.get(Geofence, gid)
    if not g:
        raise HTTPException(404)
    for k, v in body.model_dump().items():
        setattr(g, k, v)
    db.commit()
    bump_config()
    return g


@router.delete("/geofences/{gid}")
def delete_geofence(gid: int, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    g = db.get(Geofence, gid)
    if g:
        db.delete(g)
        db.commit()
        bump_config()
    return {"ok": True}
