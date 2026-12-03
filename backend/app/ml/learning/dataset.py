"""Labelled window dataset (DB rows in action_samples + .npz files in data/action_dataset/<task>/).

Train / holdout split is decided per *group* (one recording session, one corrected event, one
imported video) so near-duplicate windows from the same clip never end up on both sides. For each
task+label, the 2nd, 7th, 12th, ... group goes to holdout (~20%) and stays there forever, so every
retrain is compared on data no model has trained on. Pseudo-labels are never used for holdout.
"""
from __future__ import annotations

import uuid
from collections import defaultdict
from datetime import datetime

from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session

from ...config import settings
from ...db import SessionLocal
from ...models import ActionSample
from .windows import load_window, save_window

HUMAN_SOURCES = ("recorded", "confirmed", "corrected", "imported")
HOLDOUT_EVERY = 5


def _split_for(db: Session, task: str, label: str, group: str, source: str) -> str:
    if source == "pseudo":
        return "train"
    existing = db.scalar(select(ActionSample.split).where(ActionSample.task == task, ActionSample.group == group).limit(1))
    if existing:
        return existing
    n_groups = db.scalar(select(func.count(distinct(ActionSample.group))).where(
        ActionSample.task == task, ActionSample.label == label, ActionSample.source != "pseudo")) or 0
    return "holdout" if (n_groups + 1) % HOLDOUT_EVERY == 2 else "train"


def add_sample(task: str, window: dict, label: str, source: str, group: str, *, device_id: int | None = None,
               event_id: int | None = None, user_id: int | None = None, weight: float = 1.0,
               db: Session | None = None) -> ActionSample:
    own = db is None
    db = db or SessionLocal()
    try:
        path = settings.action_dataset_dir / task / f"{uuid.uuid4().hex}.npz"
        save_window(path, window)
        s = ActionSample(task=task, label=label, source=source, group=group[:64], weight=weight, path=str(path),
                         split=_split_for(db, task, label, group[:64], source),
                         device_id=device_id, event_id=event_id, user_id=user_id)
        db.add(s)
        db.commit()
        return s
    finally:
        if own:
            db.close()


def stats(task: str) -> dict:
    """{label: {source: n, ..., "holdout": n, "total": n}} plus totals."""
    with SessionLocal() as db:
        rows = db.execute(select(ActionSample.label, ActionSample.source, ActionSample.split, func.count())
                          .where(ActionSample.task == task)
                          .group_by(ActionSample.label, ActionSample.source, ActionSample.split)).all()
    by_label: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for label, source, split, n in rows:
        by_label[label][source] += n
        by_label[label]["total"] += n
        if split == "holdout":
            by_label[label]["holdout"] += n
    for lab in settings.labels_for(task):
        by_label.setdefault(lab, defaultdict(int))
    return {k: dict(v) for k, v in sorted(by_label.items())}


def load_split(task: str, split: str, include_pseudo: bool = False) -> list[tuple[ActionSample, dict]]:
    with SessionLocal() as db:
        q = select(ActionSample).where(ActionSample.task == task, ActionSample.split == split)
        if not include_pseudo:
            q = q.where(ActionSample.source != "pseudo")
        rows = list(db.scalars(q.order_by(ActionSample.id)))
    out = []
    for r in rows:
        try:
            out.append((r, load_window(r.path)))
        except (FileNotFoundError, OSError, KeyError, ValueError):
            continue  # file removed by hand: skip
    return out


def human_samples_since(task: str, since: datetime | None) -> int:
    with SessionLocal() as db:
        q = select(func.count()).select_from(ActionSample).where(ActionSample.task == task,
                                                                  ActionSample.source.in_(HUMAN_SOURCES))
        if since is not None:
            q = q.where(ActionSample.created_at > since)
        return db.scalar(q) or 0
