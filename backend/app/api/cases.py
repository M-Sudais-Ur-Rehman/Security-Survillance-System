"""Alert case management: assign, escalate, annotate, resolve and reopen alerts, singly or in bulk.

Every change is written to the alert's case timeline (EventActivity) and pushed to all dashboards as an
``event_update`` message so operators working the same queue see each other's actions immediately.
"""
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import get_current_user, require_role
from ..models import Event, EventActivity, User
from ..schemas import EventOut
from ..services.hub import hub

router = APIRouter(prefix="/api", tags=["cases"])

SEVERITIES = ["low", "medium", "high", "critical"]
STATUSES = ("new", "acknowledged", "investigating", "resolved")
Disposition = Literal["true_alarm", "false_alarm", "test", "duplicate", "other"]


class NoteIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class AssignIn(BaseModel):
    user_id: int | None = None  # None = unassign
    note: str | None = None


class EscalateIn(BaseModel):
    severity: Literal["low", "medium", "high", "critical"] | None = None  # None = one level up
    note: str | None = None
    notify: bool = True


class StatusIn(BaseModel):
    status: Literal["new", "acknowledged", "investigating", "resolved"]
    disposition: Disposition | None = None
    note: str | None = None


class BulkIn(BaseModel):
    ids: list[int] = Field(min_length=1, max_length=1000)
    action: Literal["ack", "assign", "resolve", "investigate"]
    user_id: int | None = None
    disposition: Disposition | None = None
    note: str | None = None


class ActivityOut(BaseModel):
    id: int
    ts: datetime
    user_id: int | None
    username: str | None
    kind: str
    text: str
    data: dict

    model_config = {"from_attributes": True}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _log(db: Session, ev: Event, user: User, kind: str, text: str = "", **data) -> None:
    db.add(EventActivity(event_id=ev.id, user_id=user.id, username=user.username, kind=kind, text=text or "", data=data))


def _get(db: Session, event_id: int) -> Event:
    ev = db.get(Event, event_id)
    if not ev:
        raise HTTPException(404, "Event not found")
    return ev


def _ack(db: Session, ev: Event, user: User) -> None:
    if ev.acknowledged_at is None:
        ev.acknowledged_by, ev.acknowledged_at = user.id, _now()
        _log(db, ev, user, "ack", "Acknowledged")
    if (ev.case_status or "new") == "new":
        ev.case_status = "acknowledged"


def _assign(db: Session, ev: Event, user: User, target: User | None, note: str | None = None) -> None:
    if ev.assigned_to == (target.id if target else None):
        return
    if target:
        _ack(db, ev, user)
    ev.assigned_to = target.id if target else None
    _log(db, ev, user, "assign", note or (f"Assigned to {target.username}" if target else "Unassigned"),
         assignee=target.username if target else None, assignee_id=target.id if target else None)
    if target:
        if ev.case_status in ("new", "acknowledged"):
            ev.case_status = "investigating"


def _set_status(db: Session, ev: Event, user: User, status: str, disposition: str | None, note: str | None) -> None:
    cur = ev.case_status or "new"
    if status == "resolved":
        _ack(db, ev, user)
        ev.case_status, ev.resolved_at, ev.resolved_by, ev.disposition = "resolved", _now(), user.id, disposition or "other"
        _log(db, ev, user, "resolve", note or "", disposition=ev.disposition)
    elif cur == "resolved":  # reopen
        ev.case_status, ev.resolved_at, ev.resolved_by, ev.disposition = status if status != "new" else "acknowledged", None, None, None
        _log(db, ev, user, "reopen", note or "Reopened")
    else:
        if status in ("acknowledged", "investigating"):
            _ack(db, ev, user)
        ev.case_status = status
        _log(db, ev, user, "status", note or "", status=status)


def _user(db: Session, user_id: int | None) -> User | None:
    if user_id is None:
        return None
    u = db.get(User, user_id)
    if not u or not u.is_active:
        raise HTTPException(400, "Unknown or inactive user")
    if u.role == "viewer":
        raise HTTPException(400, "Viewers cannot be assigned alerts")
    return u


async def _push(events: list[Event]) -> None:
    for ev in events:
        await hub.broadcast({"type": "event_update", "event": EventOut.model_validate(ev).model_dump(mode="json")})


def _done(db: Session, bg: BackgroundTasks, events: list[Event]) -> None:
    db.commit()
    for ev in events:
        db.refresh(ev)
    bg.add_task(_push, events)


@router.get("/users/directory")
def user_directory(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    """Who alerts can be assigned to (operators and admins). Readable by every signed-in user."""
    rows = db.scalars(select(User).where(User.is_active.is_(True), User.role != "viewer").order_by(User.username))
    return [{"id": u.id, "username": u.username, "role": u.role} for u in rows]


@router.get("/events/counts")
def counts(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """Queue counters for badges and KPI tiles (server truth, not just what this browser has seen)."""
    since = _now() - timedelta(hours=24)
    rows = db.execute(select(Event.severity, Event.case_status, Event.assigned_to, Event.acknowledged_at, Event.ts,
                             Event.resolved_at).where(Event.alert.is_(True), (Event.case_status != "resolved")
                                                      | Event.case_status.is_(None) | (Event.ts >= since))).all()
    active = [r for r in rows if (r[1] or "new") != "resolved"]
    new = [r for r in active if r[3] is None]
    by_sev = {s: sum(1 for r in active if r[0] == s) for s in SEVERITIES}
    tta = [(_aware(r[3]) - _aware(r[4])).total_seconds() for r in rows if r[3] is not None and _aware(r[4]) >= since]
    oldest = min((_aware(r[4]) for r in new), default=None)
    return {"active": len(active), "unacknowledged": len(new),
            "investigating": sum(1 for r in active if r[1] == "investigating"),
            "mine": sum(1 for r in active if r[2] == user.id), "unassigned": sum(1 for r in active if r[2] is None),
            "critical_unacknowledged": sum(1 for r in new if r[0] in ("high", "critical")),
            "by_severity": by_sev,
            "resolved_24h": sum(1 for r in rows if r[5] is not None and _aware(r[5]) >= since),
            "alerts_24h": sum(1 for r in rows if _aware(r[4]) >= since),
            "mtta_24h_seconds": round(sum(tta) / len(tta), 1) if tta else None,
            "oldest_unacknowledged": oldest.isoformat() if oldest else None}


@router.get("/events/{event_id}/activity", response_model=list[ActivityOut])
def activity(event_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    _get(db, event_id)
    return list(db.scalars(select(EventActivity).where(EventActivity.event_id == event_id).order_by(EventActivity.id)))


@router.post("/events/{event_id}/notes", response_model=ActivityOut)
def add_note(event_id: int, body: NoteIn, bg: BackgroundTasks, db: Session = Depends(get_db),
             user: User = Depends(require_role("operator"))):
    ev = _get(db, event_id)
    row = EventActivity(event_id=ev.id, user_id=user.id, username=user.username, kind="note", text=body.text.strip(), data={})
    db.add(row)
    db.commit()
    db.refresh(row)
    bg.add_task(hub.broadcast, {"type": "event_activity", "event_id": ev.id})
    return row


@router.post("/events/{event_id}/assign", response_model=EventOut)
def assign(event_id: int, body: AssignIn, bg: BackgroundTasks, db: Session = Depends(get_db),
           user: User = Depends(require_role("operator"))):
    ev = _get(db, event_id)
    _assign(db, ev, user, _user(db, body.user_id), body.note)
    _done(db, bg, [ev])
    return ev


@router.post("/events/{event_id}/escalate", response_model=EventOut)
def escalate(event_id: int, body: EscalateIn, bg: BackgroundTasks, db: Session = Depends(get_db),
             user: User = Depends(require_role("operator"))):
    ev = _get(db, event_id)
    cur = ev.severity if ev.severity in SEVERITIES else "low"
    new = body.severity or SEVERITIES[min(len(SEVERITIES) - 1, SEVERITIES.index(cur) + 1)]
    if SEVERITIES.index(new) <= SEVERITIES.index(cur) and body.severity is None:
        raise HTTPException(400, "Already at the highest severity")
    ev.severity, ev.alert = new, True
    if ev.case_status in (None, "new", "acknowledged", "resolved"):
        ev.case_status, ev.resolved_at, ev.resolved_by, ev.disposition = "investigating", None, None, None
    _ack(db, ev, user)
    _log(db, ev, user, "escalate", body.note or "", **{"from": cur, "to": new})
    _done(db, bg, [ev])
    if body.notify:
        from ..notify import dispatch
        payload = EventOut.model_validate(ev).model_dump(mode="json")
        payload.update(event_type=ev.type, rule=f"escalated by {user.username}")
        dispatch(payload, ev.snapshot_path)
    return ev


@router.post("/events/{event_id}/status", response_model=EventOut)
def set_status(event_id: int, body: StatusIn, bg: BackgroundTasks, db: Session = Depends(get_db),
               user: User = Depends(require_role("operator"))):
    ev = _get(db, event_id)
    _set_status(db, ev, user, body.status, body.disposition, body.note)
    _done(db, bg, [ev])
    return ev


@router.post("/events/bulk", response_model=list[EventOut])
def bulk(body: BulkIn, bg: BackgroundTasks, db: Session = Depends(get_db), user: User = Depends(require_role("operator"))):
    events = list(db.scalars(select(Event).where(Event.id.in_(body.ids))))
    target = _user(db, body.user_id) if body.action == "assign" else None
    for ev in events:
        if body.action == "ack":
            _ack(db, ev, user)
        elif body.action == "assign":
            _assign(db, ev, user, target, body.note)
        elif body.action == "investigate":
            _set_status(db, ev, user, "investigating", None, body.note)
        else:
            _set_status(db, ev, user, "resolved", body.disposition, body.note)
    _done(db, bg, events)
    return events
