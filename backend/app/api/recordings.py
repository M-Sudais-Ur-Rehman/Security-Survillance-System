from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import get_current_user, require_role
from ..models import Recording, User
from ..schemas import RecordingOut

router = APIRouter(prefix="/api/recordings", tags=["recordings"])


@router.get("", response_model=list[RecordingOut])
def list_recordings(device_id: int | None = None, since: datetime | None = None, until: datetime | None = None,
                    trigger: str | None = None, limit: int = 200,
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
    return list(db.scalars(q.order_by(Recording.started_at.desc()).limit(limit)))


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
        db.delete(rec)
        db.commit()
    return {"ok": True}
