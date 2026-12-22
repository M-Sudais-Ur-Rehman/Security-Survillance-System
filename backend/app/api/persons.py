"""Enrolment of specific persons for face recognition."""
import uuid

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..db import SessionLocal, get_db
from ..deps import get_current_user, require_role
from ..ml.face import get_face_recognizer
from ..models import FaceEmbedding, Person, User
from ..schemas import PersonOut

router = APIRouter(prefix="/api/persons", tags=["persons"])


def reload_gallery() -> int:
    """Load all embeddings into the in-memory gallery used by the live pipeline.

    Embeddings made by a different face model (e.g. after switching SFace -> ArcFace or
    buffalo_s -> buffalo_l) are not comparable, so they are recomputed from the stored photos."""
    rec = get_face_recognizer()
    with SessionLocal() as db:
        if rec.available:
            stale = [f for f in db.scalars(select(FaceEmbedding)) if f.model != rec.model_name]
            for f in stale:
                img = cv2.imread(f.image_path)
                emb = rec.embed_largest(img) if img is not None else None
                if emb is None:
                    continue
                f.embedding, f.model = emb.astype(np.float32).tobytes(), rec.model_name
            if stale:
                db.commit()
        rows = db.execute(select(FaceEmbedding.person_id, Person.name, FaceEmbedding.embedding)
                          .join(Person, Person.id == FaceEmbedding.person_id)).all()
    gallery = [(pid, name, np.frombuffer(emb, dtype=np.float32)) for pid, name, emb in rows]
    rec.set_gallery(gallery)
    return len(rec.gallery_ids)


def duplicate_matches(embs: list[np.ndarray], exclude: int | None = None,
                      threshold: float | None = None) -> list[dict]:
    """Enrolled people whose faces look like these embeddings (duplicate enrolment check)."""
    rec = get_face_recognizer()
    thr = settings.identity_enroll_duplicate_threshold if threshold is None else threshold
    best: dict[int, dict] = {}
    for e in embs:
        e = e / (np.linalg.norm(e) + 1e-9)
        for pid, name, sim in rec.match(e):
            if pid == exclude or sim < thr:
                continue
            if pid not in best or sim > best[pid]["similarity"]:
                best[pid] = {"person_id": pid, "name": name, "similarity": round(float(sim), 3)}
    return sorted(best.values(), key=lambda m: -m["similarity"])


CONSISTENCY_MIN = 0.3  # same person: 0.72-0.95 on the live enrolments; the mixed set of 2026-12-22 had 0.25


def consistency_problem(embs: list[np.ndarray], min_sim: float | None = None) -> str | None:
    """Photos of one enrolment should show one person: a pair far below the match threshold means
    someone else is in the set (a classic cause of false matches later)."""
    if len(embs) < 2:
        return None
    m = np.stack([e / (np.linalg.norm(e) + 1e-9) for e in embs])
    sim = m @ m.T
    worst = float(sim[np.triu_indices(len(embs), 1)].min())
    if worst < (CONSISTENCY_MIN if min_sim is None else min_sim):
        return f"the photos seem to show different people (lowest similarity {worst:.2f})"
    return None


def _out(p: Person) -> PersonOut:
    out = PersonOut.model_validate(p)
    out.face_count = len(p.faces)
    return out


@router.get("", response_model=list[PersonOut])
def list_persons(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return [_out(p) for p in db.scalars(select(Person))]


@router.post("", response_model=PersonOut)
async def enroll(name: str = Form(...), category: str = Form("watchlist"), notes: str = Form(""),
                 photos: list[UploadFile] = File(...), force: bool = Form(False),
                 db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    """Create a person from 1..N face photos (3-5 photos from different angles works best).

    Duplicate detection: refused with 409 if the face already belongs to an enrolled person or if the
    photos show different people, unless force=true."""
    rec = get_face_recognizer()
    if not rec.available:
        raise HTTPException(503, "Face models not installed. Run scripts/download_models.py")
    person = Person(name=name, category=category, notes=notes)
    db.add(person)
    db.flush()
    problems, good = [], []
    for photo in photos:
        data = await photo.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            problems.append(f"{photo.filename}: not an image")
            continue
        emb, status = rec.enroll_face(img, strict=True)
        if emb is None:
            problems.append(f"{photo.filename}: {status}")
            continue
        good.append((data, emb))
    if not good:
        db.rollback()
        raise HTTPException(400, "No usable face in the uploaded photos: " + "; ".join(problems))
    if not force:
        dups = duplicate_matches([e for _, e in good])
        mixed = consistency_problem([e for _, e in good])
        if dups or mixed:
            db.rollback()
            raise HTTPException(409, {"message": "Possible duplicate enrolment" if dups else mixed,
                                      "duplicates": dups, "consistency": mixed})
    for data, emb in good:
        path = settings.faces_dir / f"{person.id}_{uuid.uuid4().hex[:8]}.jpg"
        path.write_bytes(data)
        db.add(FaceEmbedding(person_id=person.id, embedding=emb.astype(np.float32).tobytes(), image_path=str(path),
                             model=rec.model_name))
    db.flush()
    db.commit()
    reload_gallery()
    return _out(person)


@router.get("/duplicates")
def enrolment_duplicates(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    """Pairs of enrolled people whose faces match each other (the same person enrolled twice, or a
    bad photo in one of them). Compares every stored face of every person."""
    rec = get_face_recognizer()
    if not len(rec.gallery_ids):
        return []
    thr = settings.identity_enroll_duplicate_threshold
    sims = rec.gallery @ rec.gallery.T
    best: dict[tuple[int, int], float] = {}
    ids = [pid for pid, _ in rec.gallery_ids]
    names = {pid: name for pid, name in rec.gallery_ids}
    for i, j in zip(*np.where(np.triu(sims >= thr, 1))):
        a, b = ids[i], ids[j]
        if a == b:
            continue
        k = (min(a, b), max(a, b))
        best[k] = max(best.get(k, 0.0), float(sims[i, j]))
    return [{"person_a": a, "name_a": names[a], "person_b": b, "name_b": names[b], "similarity": round(s, 3)}
            for (a, b), s in sorted(best.items(), key=lambda kv: -kv[1])]


@router.get("/{person_id}/photo")
def photo(person_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    p = db.get(Person, person_id)
    if not p or not p.faces:
        raise HTTPException(404)
    return FileResponse(p.faces[0].image_path, media_type="image/jpeg")


@router.delete("/{person_id}")
def delete_person(person_id: int, db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    p = db.get(Person, person_id)
    if p:
        db.delete(p)
        db.commit()
        from ..ml.reid import get_reid
        reid = get_reid()
        with reid.lock:
            for g in reid.ids.values():
                if g.person_id == person_id:
                    g.person_id, g.person_name, g.dirty = None, None, True
    reload_gallery()
    return {"ok": True}
