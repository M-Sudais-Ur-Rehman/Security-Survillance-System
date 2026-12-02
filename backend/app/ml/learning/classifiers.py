"""Window classifiers. All share: .arch, .classes, predict_proba(windows) -> (n, len(classes)).

* GBMClassifier  : gradient-boosted trees on handcrafted window features. CPU, trains in seconds,
                   strong with little data (tens of samples per class).
* STGCNClassifier: graph network on the skeleton sequence (stgcn.py). Better with more data /
                   public datasets; uses the GPU when there is one.
* RulesBaseline  : the original hand-written rules, wrapped so they can be scored on the same holdout
                   set. Version 0 in the registry = "use the rules".
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .windows import handcrafted, mirror


class GBMClassifier:
    arch = "gbm"

    def __init__(self) -> None:
        self.classes: list[str] = []
        self.clf = None
        self.train_info: dict = {}

    def fit(self, windows: list[dict], labels: list[str], weights: np.ndarray, **_) -> "GBMClassifier":
        import time

        from sklearn.ensemble import HistGradientBoostingClassifier

        t0 = time.time()
        X = np.stack([handcrafted(w) for w in windows] + [handcrafted(mirror(w)) for w in windows])  # + mirrored copies
        y = np.concatenate([np.asarray(labels)] * 2)
        sw = np.concatenate([np.asarray(weights, dtype=float)] * 2)
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                                  min_samples_leaf=5, l2_regularization=1.0,
                                                  class_weight="balanced", random_state=0)
        self.clf.fit(X, y, sample_weight=sw)
        self.classes = [str(c) for c in self.clf.classes_]
        self.train_info = {"device": "cpu", "seconds": round(time.time() - t0, 1)}
        return self

    def predict_proba(self, windows: list[dict]) -> np.ndarray:
        p = self.clf.predict_proba(np.stack([handcrafted(w) for w in windows]))
        pm = self.clf.predict_proba(np.stack([handcrafted(mirror(w)) for w in windows]))  # test-time mirror
        return (p + pm) / 2

    def save(self, folder: Path) -> None:
        joblib.dump({"clf": self.clf, "classes": self.classes, "train_info": self.train_info}, folder / "model.joblib")

    @classmethod
    def load(cls, folder: Path, **_) -> "GBMClassifier":
        d = joblib.load(folder / "model.joblib")
        self = cls()
        self.clf, self.classes, self.train_info = d["clf"], d["classes"], d.get("train_info", {})
        return self


class RulesBaseline:
    """Replays a window through the rule-based detectors (the behaviour before learning existed)."""
    arch = "rules"

    def __init__(self, task: str, labels: list[str]) -> None:
        self.task = task
        self.classes = list(labels)

    def _one(self, w: dict) -> str:
        from ..actions import ActionRecognizer
        from ..interaction import InteractionDetector
        from ..types import Detection

        rec = ActionRecognizer()
        inter = InteractionDetector()
        seen: set[str] = set()
        label = "standing"
        for i, t in enumerate(w["t"]):
            now = float(t) + 1e6  # rules treat now=0 as "use wall clock"
            dets = [Detection(p, tuple(map(float, w["bbox"][i, p])), 1.0, w["kp"][i, p]) for p in range(w["kp"].shape[1])]
            rec(dets, now)
            if self.task == "action":
                label = dets[0].action
            else:
                seen |= {e.type for e in inter(dets, now)}
        if self.task == "action":
            return label
        if "fight" in seen:
            return "fighting"
        return "talking" if "interaction" in seen else "no_interaction"

    def predict_proba(self, windows: list[dict]) -> np.ndarray:
        out = np.zeros((len(windows), len(self.classes)))
        for i, w in enumerate(windows):
            lab = self._one(w)
            if lab in self.classes:
                out[i, self.classes.index(lab)] = 1.0
        return out


def new_classifier(arch: str, task: str, device_pref: str = "auto"):
    if arch == "gbm":
        return GBMClassifier()
    if arch == "stgcn":
        from .stgcn import STGCNClassifier  # needs torch

        return STGCNClassifier(num_person=2 if task == "interaction" else 1, device_pref=device_pref)
    raise ValueError(f"unknown arch {arch}")


def load_classifier(arch: str, folder: Path, device_pref: str = "auto"):
    if arch == "gbm":
        return GBMClassifier.load(folder)
    if arch == "stgcn":
        from .stgcn import STGCNClassifier

        return STGCNClassifier.load(folder, device_pref)
    raise ValueError(f"unknown arch {arch}")


def predict_labels(clf, windows: list[dict]) -> tuple[list[str], np.ndarray]:
    if not windows:
        return [], np.zeros(0)
    p = clf.predict_proba(windows)
    idx = p.argmax(1)
    return [clf.classes[i] for i in idx], p.max(1)
