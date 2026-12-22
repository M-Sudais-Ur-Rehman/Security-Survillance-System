"""Person identities (every person seen gets a persistent id like "G42"), the duplicate-detection
review queue, and the operator tools: name, enrol for face recognition, merge, split, forget.
See app/ml/reid.py and app/services/identities.py."""
from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import get_current_user, require_role
from ..ml.face import get_face_recognizer
from ..ml.reid import GlobalIdentity, get_reid
from ..models import Device, FaceEmbedding, Identity, IdentityConflict, IdentitySighting, Person, User, utcnow
from ..services import identities as svc

router = APIRouter(prefix="/api/identities", tags=["identities"])


class IdentityPatch(BaseModel):
    name: str | None = None
    notes: str | None = None


class MergeIn(BaseModel):
    keep: int
    absorb: list[int]


class SplitIn(BaseModel):
    sighting_ids: list[int]


class EnrollIn(BaseModel):
    name: str | None = None
    category: str = "staff"
    notes: str = ""
    force: bool = False


class ResolveIn(BaseModel):
    action: str  # merge | distinct | dismiss


def _gid(v: str | int) -> int:
    s = str(v).strip().upper()
    try:
        return int(s[1:] if s.startswith("G") else s)
    except ValueError:
        raise HTTPException(422, "identity ids look like 42 or G42")


def _row_dict(r: Identity, names: dict[int, str]) -> dict:
    return {"global_id": f"G{r.id}", "id": r.id, "name": r.name, "display_name": r.name or names.get(r.person_id),
            "person_id": r.person_id, "person_name": names.get(r.person_id), "notes": r.notes or "",
            "first_seen": r.first_seen, "last_seen": r.last_seen, "face_obs": r.face_obs or 0,
            "has_face": r.face_sig is not None, "has_body": r.body_sig is not None, "devices": r.devices or [],
            "wearable_ids": r.wearable_ids or [], "status": r.status, "merged_into": r.merged_into,
            "thumb": bool(r.thumb_path), "active_on": [], "sighting_count": None, "sightings": []}


def _flush() -> None:
    svc.flush()  # the database is a few seconds behind the live registry otherwise


def _publish(events) -> None:
    import asyncio
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    loop.create_task(svc.publish(events))


@router.get("")
def list_identities(q: str = "", named: str = "any", minutes: float | None = None, active: bool = False,
                    limit: int = 100, offset: int = 0, db: Session = Depends(get_db),
                    _: User = Depends(get_current_user)):
    """Identities, most recently seen first. named = any | named | unnamed | enrolled;
    minutes = seen in the last N minutes; active = on camera right now."""
    _flush()
    names = dict(db.execute(select(Person.id, Person.name)).all())
    live = {g["id"]: g for g in get_reid().snapshot()}
    stmt = select(Identity).where(Identity.status == "active")
    if minutes:
        stmt = stmt.where(Identity.last_seen >= time.time() - minutes * 60)
    if named == "named":
        stmt = stmt.where(or_(Identity.name.is_not(None), Identity.person_id.is_not(None)))
    elif named == "unnamed":
        stmt = stmt.where(Identity.name.is_(None), Identity.person_id.is_(None))
    elif named == "enrolled":
        stmt = stmt.where(Identity.person_id.is_not(None))
    rows = list(db.scalars(stmt.order_by(Identity.last_seen.desc())))
    out = []
    for r in rows:
        d = live.get(r.id) or _row_dict(r, names)
        if live.get(r.id):
            d["person_name"] = d["person_name"] or names.get(r.person_id)
            d["display_name"] = d["name"] or d["person_name"]
        if active and not d["active_on"]:
            continue
        if q:
            ql = q.lower().lstrip("g") if q.lower().startswith("g") and q[1:].isdigit() else q.lower()
            if ql != str(r.id) and ql not in (d["display_name"] or "").lower() and ql not in (d["notes"] or "").lower():
                continue
        out.append(d)
    open_conflicts = db.scalars(select(IdentityConflict).where(IdentityConflict.status == "open")).all()
    flagged: dict[int, int] = {}
    for c in open_conflicts:
        for gid in (c.identity_a, c.identity_b):
            if gid:
                flagged[gid] = flagged.get(gid, 0) + 1
    for d in out:
        d["open_conflicts"] = flagged.get(d["id"], 0)
    return {"total": len(out), "items": out[offset:offset + limit]}


@router.get("/stats")
def stats(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    _flush()
    now = time.time()
    rows = db.execute(select(Identity.last_seen, Identity.name, Identity.person_id, Identity.face_sig.is_not(None))
                      .where(Identity.status == "active")).all()
    merged = db.scalar(select(Identity.id).where(Identity.status == "merged").limit(1)) is not None
    conflicts = db.execute(select(IdentityConflict.kind, IdentityConflict.status)).all()
    return {"identities": len(rows), "seen_24h": sum(1 for r in rows if now - r[0] < 86400),
            "seen_1h": sum(1 for r in rows if now - r[0] < 3600),
            "named": sum(1 for r in rows if r[1] or r[2]), "enrolled": sum(1 for r in rows if r[2]),
            "with_face": sum(1 for r in rows if r[3]),
            "on_camera_now": sum(1 for g in get_reid().snapshot() if g["active_on"]),
            "merged_any": merged,
            "open_conflicts": sum(1 for k, s in conflicts if s == "open"),
            "conflicts_by_kind": {k: sum(1 for kk, s in conflicts if kk == k and s == "open") for k, _ in conflicts}}


# ---------- conflicts (duplicate detection review queue) ----------
@router.get("/conflicts")
def list_conflicts(status: str = "open", kind: str | None = None, limit: int = 200, db: Session = Depends(get_db),
                   _: User = Depends(get_current_user)):
    _flush()
    stmt = select(IdentityConflict)
    if status != "all":
        stmt = stmt.where(IdentityConflict.status == status)
    if kind:
        stmt = stmt.where(IdentityConflict.kind == kind)
    rows = db.scalars(stmt.order_by(IdentityConflict.created_at.desc()).limit(limit)).all()
    devices = dict(db.execute(select(Device.id, Device.name)).all())
    persons = dict(db.execute(select(Person.id, Person.name)).all())
    reid = get_reid()
    out = []
    for c in rows:
        def ident(gid):
            if not gid:
                return None
            g = reid.get(gid)
            if g is not None:
                return {"id": g.gid, "global_id": g.label, "display_name": g.display_name, "thumb": bool(g.thumb),
                        "last_seen": g.last_seen, "merged": g.gid != gid}
            r = db.get(Identity, gid)
            return r and {"id": r.id, "global_id": f"G{r.id}", "display_name": r.name or persons.get(r.person_id),
                          "thumb": bool(r.thumb_path), "last_seen": r.last_seen, "merged": r.status == "merged"}
        out.append({"id": c.id, "created_at": c.created_at.isoformat(), "kind": c.kind, "status": c.status,
                    "severity": c.severity, "score": c.score, "data": c.data or {},
                    "identity_a": ident(c.identity_a), "identity_b": ident(c.identity_b),
                    "person_a": c.person_a and {"id": c.person_a, "name": persons.get(c.person_a)},
                    "person_b": c.person_b and {"id": c.person_b, "name": persons.get(c.person_b)},
                    "device_a": c.device_a and {"id": c.device_a, "name": devices.get(c.device_a)},
                    "device_b": c.device_b and {"id": c.device_b, "name": devices.get(c.device_b)}})
    return out


@router.post("/conflicts/{conflict_id}/resolve")
def resolve_conflict(conflict_id: int, body: ResolveIn, db: Session = Depends(get_db),
                     user: User = Depends(require_role("operator"))):
    c = db.get(IdentityConflict, conflict_id)
    if c is None:
        raise HTTPException(404)
    reid = get_reid()
    if body.action == "merge":
        if not (c.identity_a and c.identity_b):
            raise HTTPException(400, "this conflict is not between two identities")
        a, b = svc.ensure_loaded(c.identity_a), svc.ensure_loaded(c.identity_b)
        if a is None or b is None:
            raise HTTPException(404, "identity no longer exists")
        keep, other = (a, b) if (a.first_seen or a.last_seen) <= (b.first_seen or b.last_seen) else (b, a)
        reid.merge(keep.gid, other.gid)
        c.status = "merged"
    elif body.action == "distinct":
        if not (c.identity_a and c.identity_b):
            raise HTTPException(400, "this conflict is not between two identities")
        if svc.ensure_loaded(c.identity_a) is None or svc.ensure_loaded(c.identity_b) is None:
            raise HTTPException(404, "identity no longer exists")
        reid.mark_distinct(c.identity_a, c.identity_b)
        c.status = "distinct"
    elif body.action == "dismiss":
        c.status = "dismissed"
    else:
        raise HTTPException(422, "action must be merge, distinct or dismiss")
    c.resolved_by, c.resolved_at = user.id, utcnow()
    db.commit()
    _flush()
    return {"ok": True, "status": c.status}


@router.post("/scan")
def scan_now(_: User = Depends(require_role("operator"))):
    """Run the duplicate scan now (it also runs every 30 s)."""
    actions = get_reid().scan_duplicates()
    _publish(svc.flush())
    return {"actions": actions}


@router.post("/merge")
def merge(body: MergeIn, _: User = Depends(require_role("operator"))):
    reid = get_reid()
    keep = svc.ensure_loaded(body.keep)
    if keep is None:
        raise HTTPException(404, f"G{body.keep} not found")
    for gid in body.absorb:
        if svc.ensure_loaded(gid) is None:
            raise HTTPException(404, f"G{gid} not found")
    for gid in body.absorb:
        keep = reid.merge(keep.gid, gid)
    _flush()
    return keep.to_dict()


# ---------- one identity ----------
@router.get("/sightings/{sighting_id}/thumb")
def sighting_thumb(sighting_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    s = db.get(IdentitySighting, sighting_id)
    if s is None or not s.thumb_path or not Path(s.thumb_path).exists():
        for g in get_reid().ids.values():  # not flushed yet
            for x in g.sightings:
                if x.sid == sighting_id and x.thumb and Path(x.thumb).exists():
                    return FileResponse(x.thumb, media_type="image/jpeg")
        raise HTTPException(404)
    return FileResponse(s.thumb_path, media_type="image/jpeg")


def _live(gid: int) -> GlobalIdentity:
    g = svc.ensure_loaded(gid)
    if g is None:
        raise HTTPException(404, f"G{gid} not found")
    return g


@router.get("/{gid}")
def get_identity(gid: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    g = _live(_gid(gid))
    _flush()
    d = g.to_dict(sightings=0)
    rows = db.scalars(select(IdentitySighting).where(IdentitySighting.identity_id == g.gid)
                      .order_by(IdentitySighting.first.desc()).limit(300)).all()
    d["sightings"] = [{"id": s.id, "device_id": s.device_id, "device_name": s.device_name, "first": s.first,
                       "last": s.last, "seconds": round(s.last - s.first, 1), "via": s.via,
                       "has_face": s.face_sig is not None, "thumb": bool(s.thumb_path)} for s in rows]
    d["sighting_count"] = len(d["sightings"])
    wearables = set(g.wearable_ids)
    stmt = select(Device).where(Device.id.in_(wearables)) if wearables else None
    devs = list(db.scalars(stmt)) if stmt is not None else []
    if g.person_id is not None:
        devs += [x for x in db.scalars(select(Device).where(Device.person_id == g.person_id)) if x.id not in wearables]
    d["wearables"] = [{"id": x.id, "name": x.name, "assigned": x.person_id is not None and x.person_id == g.person_id,
                       "lat": x.last_lat, "lon": x.last_lon, "battery": x.battery,
                       "last_seen": x.last_seen.isoformat() if x.last_seen else None} for x in devs]
    d["conflicts"] = [{"id": c.id, "kind": c.kind, "status": c.status, "severity": c.severity,
                       "created_at": c.created_at.isoformat(), "other": c.identity_b if c.identity_a == g.gid else c.identity_a,
                       "data": c.data or {}}
                      for c in db.scalars(select(IdentityConflict).where(
                          or_(IdentityConflict.identity_a == g.gid, IdentityConflict.identity_b == g.gid))
                          .order_by(IdentityConflict.created_at.desc()).limit(50))]
    d["distinct_from"] = sorted(g.distinct)
    return d


@router.get("/{gid}/thumb")
def identity_thumb(gid: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    g = _live(_gid(gid))
    path = g.thumb
    if not path or not Path(path).exists():
        s = next((s for s in reversed(g.sightings) if s.thumb and Path(s.thumb).exists()), None)
        path = s.thumb if s else None
    if not path:
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg")


@router.patch("/{gid}")
def patch_identity(gid: str, body: IdentityPatch, _: User = Depends(require_role("operator"))):
    g = _live(_gid(gid))
    fields = {}
    if "name" in body.model_fields_set:
        fields["name"] = (body.name or "").strip() or None
    if body.notes is not None:
        fields["notes"] = body.notes
    g = get_reid().update(g.gid, **fields)
    _flush()
    return g.to_dict()


@router.post("/{gid}/split")
def split_identity(gid: str, body: SplitIn, _: User = Depends(require_role("operator"))):
    g = _live(_gid(gid))
    try:
        new = get_reid().split(g.gid, body.sighting_ids)
    except ValueError as e:
        raise HTTPException(400, str(e))
    _flush()
    return {"kept": g.to_dict(), "new": new.to_dict()}


@router.delete("/{gid}")
def delete_identity(gid: str, _: User = Depends(require_role("operator"))):
    g = _live(_gid(gid))
    get_reid().delete(g.gid)
    _flush()
    return {"ok": True}


IDENTITY_ENROL_MIN = 0.45  # every pair of the number's face signatures must be this alike to enrol from it


@router.post("/{gid}/enroll")
def enroll_identity(gid: str, body: EnrollIn, db: Session = Depends(get_db),
                    _: User = Depends(require_role("operator"))):
    """Make an identity a known person: its face signatures become face-recognition enrolment, so it
    is recognised by name everywhere (and alert rules can target it). Refused with 409 if the face
    matches an already enrolled person, unless force=true."""
    from .persons import consistency_problem, duplicate_matches, reload_gallery
    g = _live(_gid(gid))
    if g.person_id is not None and db.get(Person, g.person_id) is not None:
        raise HTTPException(400, f"{g.label} is already enrolled as person {g.person_id}")
    rec = get_face_recognizer()
    sigs = [s.face_sig for s in g.sightings if s.face_sig is not None]
    if g.face_sig is not None:
        sigs.append(g.face_sig)
    if not sigs:
        raise HTTPException(400, f"{g.label} has no face observations to enrol (the face was never visible)")
    dim = rec.backend.dim if rec.available else None
    if dim is not None:
        sigs = [s for s in sigs if s.shape[0] == dim]
        if not sigs:
            raise HTTPException(400, "the stored face signatures come from a different face model")
    if not body.force:
        dups = duplicate_matches(sigs)
        if dups:
            raise HTTPException(409, {"message": "This face already matches an enrolled person", "duplicates": dups})
        # the identity's sightings can hold more than one person (a number wrongly carried over): enrolling them
        # all made one name match several people on 2026-12-22
        # a stricter bar than for photos: faces gathered automatically by a number can belong to several people
        # (2026-12-22: "qais" was enrolled from a number that held three men's faces)
        mixed = consistency_problem(sigs, IDENTITY_ENROL_MIN)
        if mixed:
            mixed += ". Enrol this person from 3-5 clear photos on the People page instead"
        if mixed:
            raise HTTPException(409, {"message": mixed, "duplicates": [], "consistency": mixed})
    name = (body.name or g.name or "").strip()
    if not name:
        raise HTTPException(422, "give the person a name")
    person = Person(name=name, category=body.category, notes=body.notes or g.notes or "")
    db.add(person)
    db.flush()
    image = ""
    if g.thumb and Path(g.thumb).exists():
        image = str(settings.faces_dir / f"{person.id}_{uuid.uuid4().hex[:8]}.jpg")
        shutil.copyfile(g.thumb, image)
    # keep the most different signatures (more pose / lighting variety), up to 8
    chosen = [sigs[-1]]
    for s in sigs[:-1]:
        if len(chosen) >= 8:
            break
        if max(float(s @ c) for c in chosen) < 0.95:
            chosen.append(s)
    for s in chosen:
        db.add(FaceEmbedding(person_id=person.id, embedding=np.asarray(s, np.float32).tobytes(), image_path=image,
                             model=rec.model_name or "arcface", quality=g.best_face_q))
    db.commit()
    get_reid().update(g.gid, person_id=person.id, person_name=person.name, name=g.name or name)
    reload_gallery()
    _flush()
    return {"person_id": person.id, "name": person.name, "embeddings": len(chosen), "identity": g.label}
