import numpy as np
import pytest

from app.config import settings
from app.db import Base, engine
from app.ml.learning import dataset
from app.ml.learning.classifiers import RulesBaseline, predict_labels
from app.ml.learning.registry import get_registry
from app.ml.learning.trainer import get_trainer
from app.ml.learning.windows import handcrafted, stgcn_input
from synth import action_window, pair_window

Base.metadata.create_all(engine)
ACTIONS = ["standing", "sitting", "punching", "walking"]


def test_features_fixed_size_any_fps_and_missing_joints():
    rng = np.random.default_rng(0)
    a, b = action_window("standing", rng, n=4), action_window("standing", rng, n=60)
    b["kp"][:, :, 13:, 2] = 0.0  # legs out of frame
    assert handcrafted(a).shape == handcrafted(b).shape
    assert stgcn_input(a).shape == (5, 32, 17, 1)
    assert stgcn_input(pair_window("talking", rng)).shape == (5, 32, 17, 2)
    assert np.isfinite(stgcn_input(b)).all()


def test_mirror_is_an_involution_and_keeps_features_sane():
    from app.ml.learning.windows import mirror

    w = action_window("punching", np.random.default_rng(11))
    back = mirror(mirror(w))
    assert np.allclose(back["kp"], w["kp"]) and np.allclose(back["bbox"], w["bbox"])
    assert np.isfinite(handcrafted(mirror(w))[:34]).all()
    pw = pair_window("fighting", np.random.default_rng(12))
    assert handcrafted(mirror(pw)).shape == handcrafted(pw).shape


def test_rules_recognise_sitting_from_leg_geometry():
    """The bug the operator saw (rules called this seated pose 'standing') is fixed by thigh angle / knee bend."""
    rng = np.random.default_rng(1)
    pred, _ = predict_labels(RulesBaseline("action", settings.labels_for("action")),
                             [action_window("sitting", rng) for _ in range(5)])
    assert pred == ["sitting"] * 5


def _fill(task, kinds, make, groups=6, per_group=5, seed=2):
    rng = np.random.default_rng(seed)
    for kind in kinds:
        for g in range(groups):
            for _ in range(per_group):
                dataset.add_sample(task, make(kind, rng), kind, "recorded", f"test:{kind}:{g}")


def test_split_is_by_group_and_stable():
    rng = np.random.default_rng(3)
    s1 = dataset.add_sample("action", action_window("lying", rng), "lying", "recorded", "g-a")
    s2 = dataset.add_sample("action", action_window("lying", rng), "lying", "recorded", "g-b")
    s3 = dataset.add_sample("action", action_window("lying", rng), "lying", "recorded", "g-b")
    assert (s1.split, s2.split, s3.split) == ("train", "holdout", "holdout")
    p = dataset.add_sample("action", action_window("lying", rng), "lying", "pseudo", "g-c")
    assert p.split == "train"


def test_retrain_promotes_only_when_better_and_rollback(monkeypatch):
    monkeypatch.setattr(settings, "action_model_archs", "gbm")
    _fill("action", ACTIONS, action_window)
    reg, trainer = get_registry("action"), get_trainer("action")
    assert reg.active_version() == 0

    r1 = trainer.run("test")
    assert r1["ok"] and r1["promoted"], r1
    assert r1["holdout"]["macro_f1"] > r1["active_before"]["holdout"]["macro_f1"]
    assert reg.active_version() == r1["version"]

    r2 = trainer.run("test again")  # same data: no improvement -> kept but not promoted
    assert r2["ok"] and not r2["promoted"]
    assert reg.active_version() == r1["version"]

    reg.activate(0, by="test", reason="rollback")
    assert reg.current()[1] is None and reg.active_version() == 0
    reg.activate(r1["version"], by="test")
    v, clf = reg.current()
    rng = np.random.default_rng(9)
    pred, _ = predict_labels(clf, [action_window(k, rng) for k in ACTIONS])
    assert pred == ACTIONS


def test_live_recognizer_uses_active_model():
    from app.ml.learning.live import LearnedActionRecognizer
    from app.ml.types import Detection

    rec = LearnedActionRecognizer()
    w = action_window("sitting", np.random.default_rng(5))
    for i, t in enumerate(w["t"]):
        d = Detection(7, tuple(map(float, w["bbox"][i, 0])), 0.9, w["kp"][i, 0])
        rec([d], float(t))
    assert d.action == "sitting" and d.action_conf > 0.5
    assert rec.window(7)["kp"].shape[1:] == (1, 17, 3)


def test_interaction_model(monkeypatch):
    monkeypatch.setattr(settings, "action_model_archs", "gbm")
    _fill("interaction", ["fighting", "talking", "no_interaction"], pair_window, seed=4)
    r = get_trainer("interaction").run("test")
    assert r["ok"] and r["promoted"], r
    assert r["holdout"]["macro_f1"] >= 0.9


def test_stgcn_trains(monkeypatch):
    pytest.importorskip("torch")
    from app.ml.learning.stgcn import STGCNClassifier

    rng = np.random.default_rng(6)
    W, y = [], []
    for k in ACTIONS:
        for _ in range(30):
            W.append(action_window(k, rng)); y.append(k)
    clf = STGCNClassifier(num_person=1, device_pref="cpu").fit(W, y, np.ones(len(y)), epochs=15, min_steps=0)
    test = [action_window(k, rng) for k in ACTIONS for _ in range(5)]
    pred, _ = predict_labels(clf, test)
    acc = np.mean([p == k for p, k in zip(pred, [k for k in ACTIONS for _ in range(5)])])
    assert acc >= 0.8, acc
    pair = STGCNClassifier(num_person=2, device_pref="cpu")
    pw = [pair_window(k, rng) for k in ("fighting", "talking") for _ in range(10)]
    pair.fit(pw, ["fighting"] * 10 + ["talking"] * 10, np.ones(20), epochs=3, min_steps=0)
    assert pair.predict_proba(pw[:2]).shape == (2, 2)


def test_feedback_api_creates_sample():
    from fastapi.testclient import TestClient

    from app.db import SessionLocal
    from app.main import app
    from app.ml.learning.windows import save_window
    from app.models import ActionSample, Event

    rel = "1/test_action.npz"
    save_window(settings.action_windows_dir / rel, action_window("sitting", np.random.default_rng(8)))
    with SessionLocal() as db:
        ev = Event(category="action", type="standing", data={"task": "action", "window_file": rel})
        db.add(ev); db.commit(); eid = ev.id
    with TestClient(app) as c:
        tok = c.post("/api/auth/login", data={"username": "admin", "password": "admin123"}).json()["access_token"]
        h = {"Authorization": f"Bearer {tok}"}
        assert c.post(f"/api/events/{eid}/feedback", json={"correct": False}, headers=h).status_code == 400
        r = c.post(f"/api/events/{eid}/feedback", json={"correct": False, "label": "sitting"}, headers=h)
        assert r.status_code == 200, r.text
        fb = r.json()["data"]["feedback"]
        assert fb["label"] == "sitting"
        r = c.post(f"/api/events/{eid}/feedback", json={"correct": True, "label": "lying"}, headers=h)  # change of mind
        assert r.json()["data"]["feedback"]["sample_id"] == fb["sample_id"]
        with SessionLocal() as db:
            assert db.get(ActionSample, fb["sample_id"]).label == "lying"
        assert c.get("/api/actions/labels", headers=h).json()["interaction"][0] == "no_interaction"
        assert c.get("/api/actions/action/dataset", headers=h).status_code == 200
        m = c.get("/api/actions/action/models", headers=h).json()
        assert m["versions"] and "history" in m
        assert c.post("/api/actions/action/models/999/activate", headers=h).status_code == 404
        assert c.get("/api/health").json()["active_models"]["action"] >= 0


def test_stabilizer_needs_two_frames_except_falling():
    from app.ml.learning.live import LabelStabilizer

    s = LabelStabilizer(hold=2)
    seq = ["standing", "sitting", "standing", "sitting", "sitting", "sitting", "falling"]
    shown = [s.update(1, l)[0] for l in seq]
    assert shown == ["standing", "standing", "standing", "standing", "sitting", "sitting", "falling"]


def test_fall_when_person_vanishes_after_dropping():
    from app.ml.anomaly import AnomalyDetector
    from app.ml.types import Detection

    def run(boxes, size=(640, 480)):
        an, evs = AnomalyDetector(), []
        for k, b in enumerate(boxes):
            evs += an([Detection(1, b, 0.9)] if b else [], 1000 + k * 0.2, size)
        return [e for e in evs if e.type == "fall"]

    falling = [(300, 100, 360, 300), (300, 120, 365, 300), (290, 170, 380, 300), (260, 250, 410, 320), None]
    assert run(falling) and run(falling)[0].data["reason"] == "lost_after_drop"
    walking_out = [(300, 100, 360, 300), (400, 100, 460, 300), (520, 100, 580, 300), (600, 100, 640, 300), None]
    assert not run(walking_out)
    standing_then_gone = [(300, 100, 360, 300)] * 4 + [None]
    assert not run(standing_then_gone)


def test_fall_when_new_track_lies_where_upright_person_vanished():
    from app.ml.anomaly import AnomalyDetector
    from app.ml.types import Detection

    an, evs = AnomalyDetector(), []
    for k in range(3):
        d = Detection(1, (300, 100, 360, 300), 0.9); d.action = "standing"
        evs += an([d], 1000 + k * 0.2, (640, 480))
    evs += an([], 1000.8, (640, 480))
    d = Detection(2, (250, 230, 420, 300), 0.6); d.action = "lying"
    evs += an([d], 1002.0, (640, 480))
    assert [e.data.get("reason") for e in evs if e.type == "fall"] == ["reappeared_lying"]
