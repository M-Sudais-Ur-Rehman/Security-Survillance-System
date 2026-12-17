from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import get_current_user, require_role
from ..models import Recording, User
from ..schemas import RecordingOut
from ..services.recorder import ensure_thumb, thumb_path

router = APIRouter(prefix="/api/recordings", tags=["recordings"])


@router.get("", response_model=list[RecordingOut])
def list_recordings(device_id: int | None = None, since: datetime | None = None, until: datetime | None = None,
                    trigger: str | None = None, limit: int = 200, offset: int = 0,
                    db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    q = select(Recording)
    if device_id is not None:
        q = q.where(Recording.device_id == device_id)
    if trigger:
        q = q.where(Recording.trigger == trigger)
    if since:
        q = q.where(Recording.started_at >= since)
    if until:
        q = q.where(Recording.started_at <= until)
    limit = max(1, min(limit, 500))
    return list(db.scalars(q.order_by(Recording.started_at.desc()).offset(max(0, offset)).limit(limit)))


@router.get("/count")
def count_recordings(device_id: int | None = None, since: datetime | None = None, until: datetime | None = None,
                     trigger: str | None = None, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    q = select(func.count(Recording.id), func.coalesce(func.sum(Recording.frames), 0))
    if device_id is not None:
        q = q.where(Recording.device_id == device_id)
    if trigger:
        q = q.where(Recording.trigger == trigger)
    if since:
        q = q.where(Recording.started_at >= since)
    if until:
        q = q.where(Recording.started_at <= until)
    n, frames = db.execute(q).one()
    return {"count": int(n), "seconds": round(int(frames) / max(settings.record_fps, 1.0))}


@router.get("/{rec_id}", response_model=RecordingOut)
def get_recording(rec_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    rec = db.get(Recording, rec_id)
    if not rec:
        raise HTTPException(404)
    return rec


@router.get("/{rec_id}/thumb")
def thumb(rec_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    """Small JPEG poster of a clip (made when the clip is recorded, or once on first request for old clips)."""
    rec = db.get(Recording, rec_id)
    if not rec or rec.ended_at is None:
        raise HTTPException(404)
    path = ensure_thumb(Path(rec.path))
    if path is None:
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@router.get("/{rec_id}/video")
def video(rec_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    """MP4 file; FileResponse supports HTTP range requests so the <video> tag can seek.
    The browser <video> tag can't send an Authorization header, so the dashboard passes ?token=."""
    rec = db.get(Recording, rec_id)
    if not rec or not Path(rec.path).exists():
        raise HTTPException(404)
    return FileResponse(rec.path, media_type="video/mp4")


@router.delete("/{rec_id}")
def delete_recording(rec_id: int, db: Session = Depends(get_db), _: User = Depends(require_role("admin"))):
    rec = db.get(Recording, rec_id)
    if rec:
        Path(rec.path).unlink(missing_ok=True)
        thumb_path(Path(rec.path)).unlink(missing_ok=True)
        db.delete(rec)
        db.commit()
    return {"ok": True}
