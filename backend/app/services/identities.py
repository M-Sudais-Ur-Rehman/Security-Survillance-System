"""Persistence and background checks for person identities (app/ml/reid.py).

* load(): identities seen within identity_retention_days are loaded into the live registry at start,
  so a person who comes back tomorrow gets the same id.
* flush(): every few seconds, new / changed identities, sightings and conflicts are written to the
  database, and each new conflict becomes an event (category "identity") so it shows on the alert feed.
* Wearable checks (need the fusion engine's live links):
  - wearable_mismatch: a wearable assigned to person A is linked (by motion) to a camera track that
    face recognition says is person B: the device was swapped or borrowed.
  - wearer_conflict: one person is assigned two wearables that report positions far apart at the same
    time: one of the devices is with someone else.
  - every wearable linked to a track is recorded on that track's identity (identity <-> device link).
* device_clone: the same device token connecting from two different addresses again and again
  (app/ws/sensor.py calls note_connection()).
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque

import numpy as np
from sqlalchemy import func, select

from ..config import settings
from ..db import SessionLocal
from ..ml.reid import GlobalIdentity, GlobalReID, Sighting, get_reid, haversine_m
from ..ml.types import DetectedEvent
from ..models import Device, Identity, IdentityConflict, IdentitySighting

log = logging.getLogger(__name__)
FLUSH_EVERY = 5.0
SCAN_EVERY = 30.0
WEARER_FAR_M = 200.0
CLONE_WINDOW_S = 120.0
CLONE_MIN_SWAPS = 3


def thumbs_dir():
    p = settings.data_dir / "identities"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _f32(b: bytes | None) -> np.ndarray | None:
    return None if not b else np.frombuffer(b, dtype=np.float32).copy()


def _bytes(v: np.ndarray | None) -> bytes | None:
    return None if v is None else v.astype(np.float32).tobytes()


# ---------- load ----------
def _identity_from_row(row: Identity, sightings: list[IdentitySighting]) -> GlobalIdentity:
    g = GlobalIdentity(row.id, face_sig=_f32(row.face_sig), body_sig=_f32(row.body_sig), face_obs=row.face_obs or 0,
                       person_id=row.person_id, name=row.name, notes=row.notes or "", first_seen=row.first_seen,
                       last_seen=row.last_seen, devices=set(row.devices or []), wearable_ids=set(row.wearable_ids or []),
                       distinct=set(row.cannot_link or []), best_face_q=row.best_face_quality or 0.0,
                       thumb=row.thumb_path, dirty=False)
    for s in sightings:
        sig = _f32(s.face_sig)
        g.sightings.append(Sighting(s.id, s.device_id or 0, s.device_name, s.first, s.last, s.via,
                                    face_sum=sig, face_n=1 if sig is not None else 0, thumb=s.thumb_path, dirty=False))
    return g


def load(reid: GlobalReID | None = None) -> int:
    reid = reid or get_reid()
    reid.thumbs_dir = thumbs_dir()
    cutoff = time.time() - settings.identity_retention_days * 86400
    with SessionLocal() as db:
        max_id = db.scalar(select(func.max(Identity.id))) or 0
        max_sid = db.scalar(select(func.max(IdentitySighting.id))) or 0
        aliases = dict(db.execute(select(Identity.id, Identity.merged_into).where(Identity.status == "merged")).all())
        rows = list(db.scalars(select(Identity).where(Identity.status == "active", Identity.last_seen >= cutoff)))
        names = {}
        if rows:
            from ..models import Person
            names = dict(db.execute(select(Person.id, Person.name)).all())
        loaded = []
        for row in rows:
            sightings = list(db.scalars(select(IdentitySighting).where(IdentitySighting.identity_id == row.id)
                                        .order_by(IdentitySighting.first.desc()).limit(50)))[::-1]
            g = _identity_from_row(row, sightings)
            g.person_name = names.get(g.person_id)
            loaded.append(g)
    with reid.lock:
        for g in loaded:
            if g.gid not in reid.ids:
                reid.ids[g.gid] = g
        reid.aliases.update({k: v for k, v in aliases.items() if v})
        reid.next_gid = max(reid.next_gid, max_id + 1)
        reid.next_sid = max(reid.next_sid, max_sid + 1)
    refresh_positions(reid)
    return len(loaded)


def ensure_loaded(gid: int, reid: GlobalReID | None = None) -> GlobalIdentity | None:
    """Bring an identity that fell out of the live registry (older than the retention window) back,
    so operator tools work on any identity."""
    reid = reid or get_reid()
    g = reid.get(gid)
    if g is not None:
        return g
    with SessionLocal() as db:
        row = db.get(Identity, gid)
        while row is not None and row.status == "merged" and row.merged_into:
            row = db.get(Identity, row.merged_into)
        if row is None:
            return None
        sightings = list(db.scalars(select(IdentitySighting).where(IdentitySighting.identity_id == row.id)
                                    .order_by(IdentitySighting.first.desc()).limit(100)))[::-1]
        g = _identity_from_row(row, sightings)
        if g.person_id:
            from ..models import Person
            p = db.get(Person, g.person_id)
            g.person_name = p.name if p else None
    with reid.lock:
        return reid.ids.setdefault(g.gid, g)


def refresh_positions(reid: GlobalReID | None = None) -> None:
    reid = reid or get_reid()
    with SessionLocal() as db:
        rows = db.execute(select(Device.id, Device.last_lat, Device.last_lon)).all()
    reid.positions = {i: (la, lo) for i, la, lo in rows if la is not None and lo is not None}
    if reid.position_fn is None:
        from .fusion import fusion

        def live_position(device_id: int):
            cam = fusion.cameras.get(device_id)
            if cam is not None and cam.position is not None:
                return cam.position()
            w = fusion.wearables.get(device_id)
            if w is not None and w.position is not None:
                return w.position()
            return None
        reid.position_fn = live_position


# ---------- flush ----------
def flush(reid: GlobalReID | None = None) -> list[tuple[int | None, DetectedEvent]]:
    """Write changes to the database. Returns the events to publish for new conflicts."""
    reid = reid or get_reid()
    with reid.lock:
        dirty: list[GlobalIdentity] = [g for g in reid.ids.values() if g.dirty]
        merged, reid.merged_out = reid.merged_out, []
        deleted, reid.deleted = reid.deleted, []
        rows, sightings = [], []
        for g in dirty + merged:
            rows.append(dict(id=g.gid, name=g.name, notes=g.notes, person_id=g.person_id, status=g.status,
                             merged_into=g.merged_into, first_seen=g.first_seen, last_seen=g.last_seen,
                             face_sig=_bytes(g.face_sig), body_sig=_bytes(g.body_sig), face_obs=g.face_obs,
                             best_face_quality=g.best_face_q, thumb_path=g.thumb, devices=sorted(g.devices),
                             wearable_ids=sorted(g.wearable_ids), cannot_link=sorted(g.distinct)))
            g.dirty = False
        for g in reid.ids.values():
            for s in g.sightings:
                if s.dirty:
                    sightings.append(dict(id=s.sid, identity_id=g.gid, device_id=s.device_id, device_name=s.device_name,
                                          first=s.first, last=s.last, via=s.via, face_sig=_bytes(s.face_sig),
                                          thumb_path=s.thumb))
                    s.dirty = False
    conflicts = reid.drain_conflicts()
    events: list[tuple[int | None, DetectedEvent]] = []
    with SessionLocal() as db:
        for r in rows:
            db.merge(Identity(**r))
        for s in sightings:
            db.merge(IdentitySighting(**s))
        for g in merged:  # older sightings that were never loaded follow the merge too
            db.query(IdentitySighting).filter(IdentitySighting.identity_id == g.gid).update(
                {IdentitySighting.identity_id: g.merged_into})
            db.query(Identity).filter(Identity.merged_into == g.gid).update({Identity.merged_into: g.merged_into})
        for gid in deleted:
            row = db.get(Identity, gid)
            if row is not None:
                for s in db.scalars(select(IdentitySighting).where(IdentitySighting.identity_id == gid)):
                    _unlink(s.thumb_path)
                    db.delete(s)
                _unlink(row.thumb_path)
                db.delete(row)
        stored = []
        for c in conflicts:
            row = IdentityConflict(kind=c["kind"], status=c.get("status", "open"), identity_a=c.get("identity_a"),
                                   identity_b=c.get("identity_b"), person_a=c.get("person_a"), person_b=c.get("person_b"),
                                   device_a=c.get("device_a"), device_b=c.get("device_b"), score=c.get("score"),
                                   severity=c.get("severity", "medium"), data=c.get("data") or {})
            db.add(row)
            stored.append((row, c))
        db.commit()
        for row, c in stored:
            events.append((row.device_b or row.device_a, conflict_event(row)))
    return events


def _unlink(path: str | None) -> None:
    if path:
        try:
            from pathlib import Path
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass


EVENT_TYPES = {"simultaneous": "simultaneous_sighting"}


def conflict_event(row: IdentityConflict) -> DetectedEvent:
    etype = EVENT_TYPES.get(row.kind, row.kind)
    if row.kind == "simultaneous" and row.severity == "low":
        etype = "simultaneous_unverified"  # camera positions unknown: shown, not alerted
    data = dict(row.data or {})
    data.update(conflict_id=row.id, identity_a=row.identity_a and f"G{row.identity_a}",
                identity_b=row.identity_b and f"G{row.identity_b}", device_a=row.device_a, device_b=row.device_b)
    return DetectedEvent("identity", etype, row.score if row.score is not None else 1.0, None, row.person_a, data)


# ---------- wearable checks ----------
def check_wearables(reid: GlobalReID | None = None, fusion_engine=None, now: float | None = None) -> None:
    from .fusion import fusion as default_fusion
    reid = reid or get_reid()
    fe = fusion_engine or default_fusion
    now = now or time.time()
    with reid.lock:
        for link in list(fe.links.values()):
            t = reid.tracks.get((link.camera_id, link.track_id))
            g = reid.ids.get(t.gid) if t and t.gid else None
            if g is None:
                continue
            if link.wearable_id not in g.wearable_ids:
                g.wearable_ids.add(link.wearable_id)
                g.dirty = True
            w = fe.wearables.get(link.wearable_id)
            if (w is not None and w.person_id is not None and g.person_id is not None and w.person_id != g.person_id
                    and link.method != "face"):
                reid._conflict("wearable_mismatch", now, (link.wearable_id, g.gid), "high", identity_a=g.gid,
                               person_a=w.person_id, person_b=g.person_id, device_a=link.wearable_id,
                               device_b=link.camera_id, score=round(link.score, 3),
                               data={"wearable": w.name, "assigned_to": w.person_name, "carried_by": g.person_name,
                                     "global_id": g.label, "link_method": link.method})
    by_person: dict[int, list] = {}
    for w in list(fe.wearables.values()):
        if w.person_id is not None and w.position is not None:
            try:
                p = w.position()
            except Exception:
                p = None
            if p:
                by_person.setdefault(w.person_id, []).append((w, p))
    for pid, devs in by_person.items():
        for i, (wa, pa) in enumerate(devs):
            for wb, pb in devs[i + 1:]:
                d = haversine_m(pa, pb)
                if d > WEARER_FAR_M:
                    reid.add_conflict("wearer_conflict", (pid, wa.device_id, wb.device_id), "high", now=now,
                                      person_a=pid, device_a=wa.device_id, device_b=wb.device_id, score=round(d),
                                      data={"person_name": wa.person_name, "distance_m": round(d),
                                            "reason": "one person's two wearables are far apart"})


# ---------- device clone ----------
_connections: dict[int, deque] = {}


def note_connection(device_id: int, device_name: str, client: str | None, replaced: bool, now: float | None = None) -> None:
    """Called for every sensor WebSocket connection. A device whose connection keeps being replaced by
    connections from different addresses is being used by two clients at once (cloned pairing link)."""
    now = now or time.time()
    q = _connections.setdefault(device_id, deque(maxlen=20))
    q.append((now, client or "?", replaced))
    recent = [(t, c, r) for t, c, r in q if now - t <= CLONE_WINDOW_S]
    hosts = {c for _, c, _ in recent}
    # ping-pong between addresses (A, B, A, B): a single network hand-over (Wi-Fi -> mobile data) is one
    # change and never counts
    swaps = sum(1 for (_, c0, _), (_, c1, r1) in zip(recent, recent[1:]) if r1 and c1 != c0)
    if swaps >= CLONE_MIN_SWAPS and len(hosts) >= 2:
        get_reid().add_conflict("device_clone", (device_id,), "high", now=now, device_a=device_id,
                                data={"device": device_name, "addresses": sorted(hosts), "replacements": swaps,
                                      "reason": "two clients are using the same device link"})


# ---------- loop ----------
async def publish(events: list[tuple[int | None, DetectedEvent]]) -> None:
    if not events:
        return
    from .events import get_event_service
    svc = get_event_service()
    for device_id, ev in events:
        try:
            await svc.handle(device_id, [ev], None)
        except Exception:
            log.exception("could not publish identity event")


def maintain(reid: GlobalReID | None = None, scan: bool = True) -> list[tuple[int | None, DetectedEvent]]:
    reid = reid or get_reid()
    try:
        check_wearables(reid)
    except Exception:
        log.exception("wearable identity check failed")
    if scan:
        reid.scan_duplicates()
    return flush(reid)


async def identity_loop() -> None:
    last_scan = last_pos = 0.0
    while True:
        await asyncio.sleep(FLUSH_EVERY)
        now = time.time()
        try:
            if now - last_pos > 60:
                await asyncio.to_thread(refresh_positions)
                last_pos = now
            scan = now - last_scan > SCAN_EVERY
            if scan:
                last_scan = now
            await publish(await asyncio.to_thread(maintain, None, scan))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("identity maintenance failed")
