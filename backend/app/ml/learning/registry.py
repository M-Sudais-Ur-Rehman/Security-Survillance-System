"""Versioned model store with an "active" pointer, per task.

  models/actions/<task>/v<N>/{model.joblib|model.pt, meta.json}
  models/actions/<task>/active.json    {"version": N}   (0 = rule-based baseline)
  models/actions/<task>/history.jsonl  every activation / rollback with who and why

Live pipelines call current(); it notices a new active.json within ~2 s and hot-swaps the model
without restarting the server. Rollback = activate an older version.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone

from ...config import settings
from .classifiers import RulesBaseline, load_classifier

log = logging.getLogger(__name__)
TASKS = ("action", "interaction")


class ModelRegistry:
    def __init__(self, task: str) -> None:
        assert task in TASKS
        self.task = task
        self.root = settings.action_models_dir / task
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cached: tuple[int, object] | None = None
        self._checked = 0.0

    # ----- versions -----
    def versions(self) -> list[dict]:
        out = []
        for d in self.root.glob("v*"):
            meta = d / "meta.json"
            if d.is_dir() and meta.exists():
                out.append(json.loads(meta.read_text()))
        return sorted(out, key=lambda m: m["version"])

    def meta(self, version: int) -> dict | None:
        p = self.root / f"v{version}" / "meta.json"
        return json.loads(p.read_text()) if p.exists() else None

    def save(self, clf, meta: dict) -> int:
        with self._lock:
            n = max([m["version"] for m in self.versions()] or [0]) + 1
            folder = self.root / f"v{n}"
            folder.mkdir()
            clf.save(folder)
            meta = {**meta, "version": n, "task": self.task, "arch": clf.arch, "classes": clf.classes,
                    "train_info": getattr(clf, "train_info", {}),
                    "created_at": datetime.now(timezone.utc).isoformat()}
            (folder / "meta.json").write_text(json.dumps(meta, indent=2))
            return n

    # ----- active pointer -----
    def active_version(self) -> int:
        p = self.root / "active.json"
        try:
            return int(json.loads(p.read_text())["version"])
        except (FileNotFoundError, ValueError, KeyError):
            return 0

    def activate(self, version: int, by: str | None = None, reason: str = "") -> None:
        if version != 0 and self.meta(version) is None:
            raise ValueError(f"version {version} does not exist")
        prev = self.active_version()
        tmp = self.root / "active.json.tmp"
        tmp.write_text(json.dumps({"version": version}))
        tmp.replace(self.root / "active.json")
        with (self.root / "history.jsonl").open("a") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "from": prev, "to": version,
                                "by": by, "reason": reason}) + "\n")
        self._checked = 0.0
        log.info("%s model: v%s -> v%s (%s)", self.task, prev, version, reason)

    def history(self, limit: int = 50) -> list[dict]:
        p = self.root / "history.jsonl"
        if not p.exists():
            return []
        return [json.loads(l) for l in p.read_text().splitlines()[-limit:]][::-1]

    # ----- loading -----
    def load(self, version: int):
        if version == 0:
            return RulesBaseline(self.task, settings.labels_for(self.task))
        meta = self.meta(version)
        return load_classifier(meta["arch"], self.root / f"v{version}", settings.action_device)

    def current(self) -> tuple[int, object | None]:
        """(active version, classifier) for live use; classifier None = use the rules directly (v0 or load failure)."""
        now = time.time()
        if self._cached is not None and now - self._checked < 2.0:
            return self._cached
        with self._lock:
            self._checked = now
            v = self.active_version()
            if self._cached is None or self._cached[0] != v:
                try:
                    self._cached = (v, None if v == 0 else self.load(v))
                except Exception:
                    log.exception("could not load %s model v%s; using rules until another version is activated", self.task, v)
                    self._cached = (v, None)
            return self._cached


_registries: dict[str, ModelRegistry] = {}


def get_registry(task: str) -> ModelRegistry:
    if task not in _registries:
        _registries[task] = ModelRegistry(task)
    return _registries[task]
