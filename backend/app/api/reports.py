"""Reporting & analytics for the dashboard's Reports page, plus the audit-log reader."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..db import get_db
from ..deps import get_current_user, require_role
from ..models import Device, Event, EventActivity, Recording, User

router = APIRouter(prefix="/api", tags=["reports"])


def _aware(ts: datetime) -> datetime:
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


@router.get("/reports/summary")
def summary(since: datetime | None = None, until: datetime | None = None, device_id: int | None = None,
            tz_offset_min: int = 0, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    """Aggregates for a time window (default: last 7 days).

    tz_offset_min is the browser's UTC offset in minutes (e.g. +300 for UTC+5) so that day buckets and the
    weekday x hour heatmap are in the operator's local time.
    """
    until = _aware(until) if until else datetime.now(timezone.utc)
    since = _aware(since) if since else until - timedelta(days=7)
    q = select(Event).where(Event.ts >= since, Event.ts <= until)
    if device_id is not None:
        q = q.where(Event.device_id == device_id)
    events = list(db.scalars(q))
    shift = timedelta(minutes=tz_offset_min)

    by_day: dict[str, dict[str, int]] = defaultdict(lambda: {"events": 0, "alerts": 0})
    heat = [[0] * 24 for _ in range(7)]  # [weekday Mon=0][hour]
    by_type: Counter = Counter()
    by_cat: Counter = Counter()
    by_sev: Counter = Counter()
    per_dev: dict[int | None, dict] = defaultdict(lambda: {"events": 0, "alerts": 0, "acked": 0, "critical": 0})
    ack_secs: list[float] = []
    points = []
    for e in events:
        local = _aware(e.ts) + shift
        day = local.strftime("%Y-%m-%d")
        by_day[day]["alerts" if e.alert else "events"] += 1
        heat[local.weekday()][local.hour] += 1
        by_type[f"{e.category}:{e.type}"] += 1
        by_cat[e.category] += 1
        d = per_dev[e.device_id]
        d["events"] += 1
        if e.alert:
            by_sev[e.severity] += 1
            d["alerts"] += 1
            d["critical"] += e.severity == "critical"
            if e.acknowledged_at:
                d["acked"] += 1
                ack_secs.append((_aware(e.acknowledged_at) - _aware(e.ts)).total_seconds())
        if e.lat is not None and e.lon is not None and len(points) < 3000:
            points.append([round(e.lat, 6), round(e.lon, 6), e.severity, e.alert])

    # fill empty days so the trend chart has a continuous axis
    days = []
    cur = (since + shift).date()
    end = (until + shift).date()
    while cur <= end and len(days) < 400:
        k = cur.isoformat()
        days.append({"day": k, **by_day.get(k, {"events": 0, "alerts": 0})})
        cur += timedelta(days=1)

    names = {d.id: d.name for d in db.scalars(select(Device))}
    recq = select(Recording).where(Recording.started_at >= since, Recording.started_at <= until)
    recs = list(db.scalars(recq))
    alerts = sum(1 for e in events if e.alert)
    acked = sum(1 for e in events if e.alert and e.acknowledged_at)
    ack_secs.sort()
    return {
        "since": since, "until": until,
        "totals": {"events": len(events), "alerts": alerts, "acknowledged": acked,
                   "ack_rate": round(acked / alerts, 3) if alerts else None,
                   "mtta_seconds": round(sum(ack_secs) / len(ack_secs), 1) if ack_secs else None,
                   "median_tta_seconds": ack_secs[len(ack_secs) // 2] if ack_secs else None,
                   "resolved": sum(1 for e in events if e.alert and e.case_status == "resolved"),
                   "false_alarms": sum(1 for e in events if e.alert and e.disposition == "false_alarm"),
                   "false_alarm_rate": (round(sum(1 for e in events if e.alert and e.disposition == "false_alarm")
                                              / max(1, sum(1 for e in events if e.alert and e.disposition)), 3)
                                        if any(e.alert and e.disposition for e in events) else None),
                   "mttr_seconds": (round(sum(r) / len(r), 1) if (r := [(_aware(e.resolved_at) - _aware(e.ts)).total_seconds()
                                                                   for e in events if e.alert and e.resolved_at]) else None),
                   "recordings": len(recs),
                   "recorded_seconds": round(sum(((_aware(r.ended_at) - _aware(r.started_at)).total_seconds()
                                                  for r in recs if r.ended_at), 0.0))},
        "by_day": days,
        "heatmap": heat,
        "by_type": [{"category": k.split(":")[0], "type": k.split(":")[1], "count": n} for k, n in by_type.most_common(15)],
        "by_category": dict(by_cat),
        "by_severity": dict(by_sev),
        "by_device": sorted([{"device_id": k, "name": names.get(k, f"Device {k}" if k else "System"), **v}
                             for k, v in per_dev.items()], key=lambda x: -x["events"]),
        "points": points,
    }


@router.get("/audit")
def audit_log(user: str | None = None, action: str | None = None, since: datetime | None = None,
              until: datetime | None = None, limit: int = 500, db: Session = Depends(get_db),
              _: User = Depends(require_role("admin"))):
    rows = audit.query(db, user=user, action=action, since=since, until=until, limit=limit)
    return [{"id": r.id, "ts": r.ts, "user_id": r.user_id, "username": r.username, "action": r.action,
             "method": r.method, "path": r.path, "status": r.status, "ip": r.ip, "detail": r.detail} for r in rows]


@router.get("/reports/incident/{event_id}")
def incident(event_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    """Everything needed for a printable incident report: the event, its device/person/acknowledger,
    the clip, and other events on the same device within +-2 minutes."""
    from fastapi import HTTPException
    from ..models import Person
    ev = db.get(Event, event_id)
    if not ev:
        raise HTTPException(404)
    dev = db.get(Device, ev.device_id) if ev.device_id else None
    person = db.get(Person, ev.person_id) if ev.person_id else None
    acker = db.get(User, ev.acknowledged_by) if ev.acknowledged_by else None
    rec = db.get(Recording, ev.recording_id) if ev.recording_id else None
    window = timedelta(minutes=2)
    related = list(db.scalars(select(Event).where(Event.device_id == ev.device_id, Event.id != ev.id,
                                                  Event.ts >= ev.ts - window, Event.ts <= ev.ts + window)
                              .order_by(Event.ts).limit(50)))
    trail = audit.query(db, action="event.", limit=5000)
    history = [{"ts": a.ts, "username": a.username, "action": a.action} for a in trail
               if a.path.startswith(f"/api/events/{event_id}/") or a.path == f"/api/sensors/feedback/{event_id}"]

    def ev_out(e: Event) -> dict:
        return {"id": e.id, "ts": e.ts, "device_id": e.device_id, "category": e.category, "type": e.type,
                "severity": e.severity, "track_id": e.track_id, "person_id": e.person_id, "confidence": e.confidence,
                "lat": e.lat, "lon": e.lon, "data": e.data, "snapshot_path": e.snapshot_path,
                "recording_id": e.recording_id, "alert": e.alert, "acknowledged_at": e.acknowledged_at}

    return {"event": ev_out(ev), "device": {"id": dev.id, "name": dev.name} if dev else None,
            "person": {"id": person.id, "name": person.name, "category": person.category} if person else None,
            "acknowledged_by": acker.username if acker else None,
            "recording": {"id": rec.id, "started_at": rec.started_at, "ended_at": rec.ended_at, "frames": rec.frames} if rec else None,
            "related": [ev_out(e) for e in related], "history": history,
            "case": {"status": ev.case_status or "new", "disposition": ev.disposition, "resolved_at": ev.resolved_at,
                     "assignee": (db.get(User, ev.assigned_to).username if ev.assigned_to and db.get(User, ev.assigned_to) else None),
                     "activity": [{"ts": a.ts, "username": a.username, "kind": a.kind, "text": a.text, "data": a.data}
                                  for a in db.scalars(select(EventActivity).where(EventActivity.event_id == ev.id)
                                                      .order_by(EventActivity.id))]}}


# ---------------- per-user notification settings ----------------
from fastapi import HTTPException  # noqa: E402

from .. import notify  # noqa: E402


@router.get("/me/notifications")
def get_my_notifications(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    n = db.scalar(select(notify.UserNotify).where(notify.UserNotify.user_id == user.id))
    return notify.to_dict(n)


@router.put("/me/notifications")
def put_my_notifications(body: notify.NotifyIn, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if body.min_severity not in notify.SEV_RANK:
        raise HTTPException(422, "min_severity must be low, medium, high or critical")
    if body.webhook_url and not body.webhook_url.startswith(("http://", "https://")):
        raise HTTPException(422, "Webhook URL must start with http:// or https://")
    n = db.scalar(select(notify.UserNotify).where(notify.UserNotify.user_id == user.id))
    if n is None:
        n = notify.UserNotify(user_id=user.id)
        db.add(n)
    data = body.model_dump()
    if data["telegram_bot_token"].startswith("•••"):  # masked value echoed back: keep the stored token
        data.pop("telegram_bot_token")
    for k, v in data.items():
        setattr(n, k, v)
    db.commit()
    return notify.to_dict(n)


@router.post("/me/notifications/test")
async def test_my_notifications(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    import asyncio
    from datetime import datetime, timezone
    n = db.scalar(select(notify.UserNotify).where(notify.UserNotify.user_id == user.id))
    if n is None:
        raise HTTPException(400, "Save your notification settings first")
    event = {"id": 0, "ts": datetime.now(timezone.utc).isoformat(), "device_id": None, "category": "system",
             "event_type": "test_notification", "severity": "high", "data": {"name": user.username}}
    res = await asyncio.to_thread(notify.deliver, {c: getattr(n, c) for c in notify.NotifyIn.model_fields},
                                  event, "Sentinel", None)
    if not res:
        raise HTTPException(400, "No channel configured: add an e-mail, Telegram chat or webhook URL")
    return res
