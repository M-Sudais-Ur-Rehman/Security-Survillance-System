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
    """Load all embeddings into the in-memory gallery used by the live pipeline."""
    with SessionLocal() as db:
        rows = db.execute(select(FaceEmbedding.person_id, Person.name, FaceEmbedding.embedding)
                          .join(Person, Person.id == FaceEmbedding.person_id)).all()
    gallery = [(pid, name, np.frombuffer(emb, dtype=np.float32)) for pid, name, emb in rows]
    get_face_recognizer().set_gallery(gallery)
    return len(gallery)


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
    for photo in photos:
        data = await photo.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        emb = rec.embed_largest(img)
        if emb is None:
            continue
        path = settings.faces_dir / f"{person.id}_{uuid.uuid4().hex[:8]}.jpg"
        path.write_bytes(data)
        db.add(FaceEmbedding(person_id=person.id, embedding=emb.astype(np.float32).tobytes(), image_path=str(path)))
    db.flush()
    if not person.faces:
        db.rollback()
        raise HTTPException(400, "No face found in the uploaded photos")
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
