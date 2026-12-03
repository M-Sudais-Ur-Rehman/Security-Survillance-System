"""Human-in-the-loop learning API: event feedback, dataset, model versions, retraining, labelled recording.

task = "action" (one person: standing, sitting, punching, falling, ...) or
       "interaction" (two people: talking, handshake, hug, pushing, fighting, no_interaction)
"""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import get_current_user, require_role
from ..ml.learning import dataset
from ..ml.learning.registry import TASKS, get_registry
from ..ml.learning.trainer import _last_trained, get_trainer, maybe_autotrain
from ..ml.learning.windows import load_window
from ..models import ActionSample, Event, User
from ..schemas import EventOut

router = APIRouter(prefix="/api", tags=["learning"])


def _task(task: str) -> str:
    if task not in TASKS:
        raise HTTPException(404, f"task must be one of {TASKS}")
    return task


class FeedbackIn(BaseModel):
    correct: bool
    label: str | None = None  # required when correct is false (and for anomaly events)


class RecordIn(BaseModel):
    device_id: int
    task: str = "action"
    label: str
    seconds: float = Field(10.0, ge=2, le=120)
    delay: float = Field(3.0, ge=0, le=30)


@router.get("/actions/labels")
def labels(_: User = Depends(get_current_user)):
    return {t: settings.labels_for(t) for t in TASKS}


@router.post("/events/{event_id}/feedback", response_model=EventOut)
def event_feedback(event_id: int, body: FeedbackIn, db: Session = Depends(get_db),
                   user: User = Depends(require_role("operator"))):
    """Operator confirms or corrects an event's label; the stored keypoint window becomes a training sample."""
    ev = db.get(Event, event_id)
    if not ev:
        raise HTTPException(404)
    data = dict(ev.data or {})
    task, rel = data.get("task"), data.get("window_file")
    if not task or not rel:
        raise HTTPException(400, "this event has no keypoint window to learn from")
    allowed = settings.labels_for(task)
    if body.correct and body.label is None:
        if ev.type not in allowed:
            raise HTTPException(400, f"'{ev.type}' is not a {task} label; pick what the person was doing")
        label = ev.type
    else:
        label = body.label or ""
    if label not in allowed:
        raise HTTPException(400, f"label must be one of {allowed}")

    source = "confirmed" if body.correct else "corrected"
    prev = data.get("feedback") or {}
    sample = db.get(ActionSample, prev["sample_id"]) if prev.get("sample_id") else None
    if sample:  # changed their mind: relabel the same sample
        sample.label, sample.source = label, source
    else:
        try:
            window = load_window(settings.action_windows_dir / rel)
        except FileNotFoundError:
            raise HTTPException(410, "keypoint window file is gone")
        sample = dataset.add_sample(task, window, label, source, f"event:{ev.id}", device_id=ev.device_id,
                                    event_id=ev.id, user_id=user.id, db=db)
    data["feedback"] = {"correct": body.correct, "label": label, "by": user.username,
                        "at": datetime.now(timezone.utc).isoformat(), "sample_id": sample.id}
    ev.data = data
    db.commit()
    maybe_autotrain(task)
    return ev


@router.get("/actions/{task}/dataset")
def dataset_stats(task: str, _: User = Depends(get_current_user)):
    return dataset.stats(_task(task))


@router.get("/actions/{task}/models")
def models(task: str, _: User = Depends(get_current_user)):
    reg = get_registry(_task(task))
    return {"active": reg.active_version(), "versions": reg.versions()[::-1], "history": reg.history()}


@router.post("/actions/{task}/models/{version}/activate")
def activate(task: str, version: int, user: User = Depends(require_role("operator"))):
    """Switch the live model; version 0 = the original rules. Also used for rollback."""
    try:
        get_registry(_task(task)).activate(version, by=user.username, reason="manual activation")
    except ValueError as e:
        raise HTTPException(404, str(e))
    return {"ok": True, "active": version}


@router.post("/actions/{task}/retrain")
def retrain(task: str, user: User = Depends(require_role("operator"))):
    started = get_trainer(_task(task)).start("manual", user.username)
    return {"started": started, "message": None if started else "a training run is already in progress"}


@router.get("/actions/{task}/training")
def training_status(task: str, _: User = Depends(get_current_user)):
    t = get_trainer(_task(task))
    return {**t.status, "new_labels": dataset.human_samples_since(task, _last_trained(task)),
            "auto_retrain_after": settings.action_auto_retrain_after}


@router.post("/actions/record")
def record_labelled(body: RecordIn, user: User = Depends(require_role("operator"))):
    """Record labelled training windows from a live phone: the largest person (or two largest for interactions)."""
    from ..services.pipeline import manager

    _task(body.task)
    if body.label not in settings.labels_for(body.task):
        raise HTTPException(400, f"label must be one of {settings.labels_for(body.task)}")
    p = manager.pipelines.get(body.device_id)
    if not p:
        raise HTTPException(409, "device is not streaming")
    return p.start_labeling(body.task, body.label, body.seconds, body.delay, user.id)


@router.get("/actions/record/{device_id}")
def record_status(device_id: int, _: User = Depends(get_current_user)):
    from ..services.pipeline import manager

    p = manager.pipelines.get(device_id)
    return (p.labeling_status() if p else None) or {"state": "idle"}
