"""Retraining with a promotion gate.

run():
  1. load train samples (human labels + capped, down-weighted pseudo-labels) and the holdout set
  2. train every architecture in ACTION_MODEL_ARCHS (gbm, stgcn) and score each on the holdout set
  3. score the currently active model (or the rules, v0) on the SAME holdout set
  4. save the best candidate as a new version; make it active only if its holdout macro-F1 beats the
     active one by ACTION_MIN_IMPROVEMENT and the holdout set is big enough to trust
Old versions are kept, so any of them can be re-activated (rollback) from the dashboard.

Triggers: the dashboard "Retrain" button, ACTION_AUTO_RETRAIN_AFTER new human labels, or every
ACTION_RETRAIN_HOURS when there is new data (auto_retrain_loop, started with the app).
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from ...config import settings
from .classifiers import new_classifier, predict_labels
from .dataset import human_samples_since, load_split
from .registry import TASKS, get_registry

log = logging.getLogger(__name__)
MIN_PER_CLASS = 5
MIN_HOLDOUT = 10
PSEUDO_MAX_RATIO = 0.5


def evaluate(clf, windows: list[dict], y: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    if not windows:
        return {"n": 0, "accuracy": None, "macro_f1": None, "per_class": {}, "confusions": []}
    pred, _ = predict_labels(clf, windows)
    labels = sorted(set(y))
    f1s = f1_score(y, pred, labels=labels, average=None, zero_division=0)
    conf = Counter((t, p) for t, p in zip(y, pred) if t != p)
    return {
        "n": len(y),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": {l: round(float(f), 4) for l, f in zip(labels, f1s)},
        "confusions": [{"true": t, "pred": p, "n": n} for (t, p), n in conf.most_common(8)],
    }


class Trainer:
    def __init__(self, task: str) -> None:
        self.task = task
        self.registry = get_registry(task)
        self.status: dict = {"state": "idle"}
        self._lock = threading.Lock()
        self.last_run_at: datetime | None = None

    @property
    def running(self) -> bool:
        return self.status.get("state") == "running"

    def start(self, reason: str, user: str | None = None) -> bool:
        """Run in a background thread. False if a run is already in progress."""
        if not self._lock.acquire(blocking=False):
            return False
        threading.Thread(target=self._run_locked, args=(reason, user), daemon=True).start()
        return True

    def _run_locked(self, reason: str, user: str | None) -> None:
        try:
            self.run(reason, user, _locked=True)
        finally:
            self._lock.release()

    def run(self, reason: str = "manual", user: str | None = None, _locked: bool = False) -> dict:
        if not _locked:
            with self._lock:
                return self.run(reason, user, _locked=True)
        t0 = time.time()
        self.status = {"state": "running", "started_at": datetime.now(timezone.utc).isoformat(), "reason": reason,
                       "step": "loading data"}
        try:
            result = self._train(reason, user)
        except Exception as e:  # report, never crash the server
            log.exception("%s retrain failed", self.task)
            result = {"ok": False, "message": f"training failed: {e}"}
        result["seconds"] = round(time.time() - t0, 1)
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        self.last_run_at = datetime.now(timezone.utc)
        self.status = {"state": "idle", "last_result": result}
        return result

    def _train(self, reason: str, user: str | None) -> dict:
        train = load_split(self.task, "train", include_pseudo=True)
        human = [(s, w) for s, w in train if s.source != "pseudo"]
        pseudo = [(s, w) for s, w in train if s.source == "pseudo"]
        rng = np.random.default_rng(0)
        cap = int(len(human) * PSEUDO_MAX_RATIO)
        if len(pseudo) > cap:
            pseudo = [pseudo[i] for i in sorted(rng.choice(len(pseudo), cap, replace=False))]
        train = human + pseudo
        counts = Counter(s.label for s, _ in train)
        classes = sorted(l for l, n in counts.items() if n >= MIN_PER_CLASS)
        skipped = {l: n for l, n in counts.items() if n < MIN_PER_CLASS}
        if len(classes) < 2:
            return {"ok": False, "promoted": False, "train_counts": dict(counts),
                    "message": f"need at least {MIN_PER_CLASS} samples for 2+ labels (have {dict(counts)})"}
        train = [(s, w) for s, w in train if s.label in classes]
        Xw = [w for _, w in train]
        y = [s.label for s, _ in train]
        wts = np.array([s.weight for s, _ in train])

        holdout = load_split(self.task, "holdout")
        Hw = [w for _, w in holdout]
        Hy = [s.label for s, _ in holdout]

        candidates = []
        for arch in [a.strip() for a in settings.action_model_archs.split(",") if a.strip()]:
            self.status["step"] = f"training {arch} on {len(y)} samples"
            try:
                clf = new_classifier(arch, self.task, settings.action_device)
                clf.fit(Xw, y, wts, epochs=settings.stgcn_epochs)
            except ImportError as e:
                log.warning("skipping %s: %s", arch, e)
                continue
            candidates.append((clf, evaluate(clf, Hw, Hy)))
        if not candidates:
            return {"ok": False, "promoted": False, "message": "no model architecture could be trained"}

        self.status["step"] = "evaluating"
        best, best_m = max(candidates, key=lambda c: c[1]["macro_f1"] or 0.0)
        active_v, _ = self.registry.current()
        try:
            active_clf = self.registry.load(active_v)
        except Exception:
            active_v, active_clf = 0, self.registry.load(0)
        active_m = evaluate(active_clf, Hw, Hy)

        cand_f1, act_f1 = best_m["macro_f1"] or 0.0, active_m["macro_f1"] or 0.0
        if len(Hy) < MIN_HOLDOUT:
            promote, why = False, (f"holdout set has {len(Hy)} samples (< {MIN_HOLDOUT}); record more sessions / "
                                   "review more events, or activate this version manually")
        elif settings.action_min_accuracy > 0 and (best_m["accuracy"] or 0.0) < settings.action_min_accuracy:
            promote, why = False, (f"holdout accuracy {best_m['accuracy']:.3f} is below the "
                                   f"{settings.action_min_accuracy:.0%} floor (ACTION_MIN_ACCURACY); kept inactive")
        elif cand_f1 >= act_f1 + settings.action_min_improvement:
            promote, why = True, f"holdout macro-F1 {cand_f1:.3f} vs v{active_v} {act_f1:.3f}"
        else:
            promote, why = False, f"not better than v{active_v} on holdout ({cand_f1:.3f} vs {act_f1:.3f})"

        meta = {
            "reason": reason, "trained_by": user, "train_counts": dict(Counter(y)), "skipped_labels": skipped,
            "n_train": len(y), "n_pseudo": len(pseudo), "holdout": best_m,
            "candidates": [{"arch": c.arch, "holdout": m} for c, m in candidates],
            "compared_to": {"version": active_v, "holdout": active_m},
            "promoted": promote, "decision": why,
        }
        version = self.registry.save(best, meta)
        if promote:
            self.registry.activate(version, by=user or "auto", reason=why)
        return {"ok": True, "version": version, "arch": best.arch, "promoted": promote, "message": why,
                "holdout": best_m, "active_before": {"version": active_v, "holdout": active_m}}


_trainers: dict[str, Trainer] = {}


def get_trainer(task: str) -> Trainer:
    if task not in _trainers:
        _trainers[task] = Trainer(task)
    return _trainers[task]


def _last_trained(task: str) -> datetime | None:
    t = get_trainer(task)
    if t.last_run_at:
        return t.last_run_at
    versions = get_registry(task).versions()
    return datetime.fromisoformat(versions[-1]["created_at"]) if versions else None


def maybe_autotrain(task: str) -> bool:
    n = settings.action_auto_retrain_after
    trainer = get_trainer(task)
    if n <= 0 or trainer.running:
        return False
    if human_samples_since(task, _last_trained(task)) >= n:
        return trainer.start(f"auto: {n}+ new labels")
    return False


async def auto_retrain_loop() -> None:
    """Background loop started with the app: count-based and time-based retraining."""
    while True:
        await asyncio.sleep(60)
        for task in TASKS:
            try:
                if await asyncio.to_thread(maybe_autotrain, task):
                    continue
                hours = settings.action_retrain_hours
                last = _last_trained(task)
                if hours > 0 and (last is None or (datetime.now(timezone.utc) - last).total_seconds() > hours * 3600):
                    if await asyncio.to_thread(human_samples_since, task, last) > 0:
                        get_trainer(task).start(f"scheduled every {hours} h")
            except Exception:
                log.exception("auto retrain check failed for %s", task)
