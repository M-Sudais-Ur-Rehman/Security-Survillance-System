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


def _out(p: Person) -> PersonOut:
    out = PersonOut.model_validate(p)
    out.face_count = len(p.faces)
    return out


@router.get("", response_model=list[PersonOut])
def list_persons(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return [_out(p) for p in db.scalars(select(Person))]


@router.post("", response_model=PersonOut)
async def enroll(name: str = Form(...), category: str = Form("watchlist"), notes: str = Form(""),
                 photos: list[UploadFile] = File(...),
                 db: Session = Depends(get_db), _: User = Depends(require_role("operator"))):
    """Create a person from 1..N face photos (3-5 photos from different angles works best)."""
    rec = get_face_recognizer()
    if not rec.available:
        raise HTTPException(503, "Face models not installed. Run scripts/download_models.py")
    person = Person(name=name, category=category, notes=notes)
    db.add(person)
    db.flush()
    problems = []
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
        path = settings.faces_dir / f"{person.id}_{uuid.uuid4().hex[:8]}.jpg"
        path.write_bytes(data)
        db.add(FaceEmbedding(person_id=person.id, embedding=emb.astype(np.float32).tobytes(), image_path=str(path),
                             model=rec.model_name))
    db.flush()
    if not person.faces:
        db.rollback()
        raise HTTPException(400, "No usable face in the uploaded photos: " + "; ".join(problems))
    db.commit()
    reload_gallery()
    return _out(person)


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
    reload_gallery()
    return {"ok": True}
