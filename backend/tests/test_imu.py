import numpy as np
import pytest

from app.ml.har import ActivityTracker
from app.ml.imu import WearableAnalyzer
from app.ml.imu_signal import CHANNELS, LABELS, WINDOW, make_features, random_rotation, resample, sliding_windows
from app.sim.imu_synth import ImuSynth


def stream(activity, seed=0, seconds=8, lead=("standing", "walking"), tail=None):
    s = ImuSynth(seed=seed)
    samples = s.generate(lead[0], 3) + s.generate(lead[1], 6) + s.generate(activity, seconds)
    if tail:
        samples += s.generate(tail, 1)
    w = WearableAnalyzer()
    events = []
    for i in range(0, len(samples), 12):  # ~5 batches per second like the phone page
        events += w.add(samples[i:i + 12])
    return w, events


@pytest.mark.parametrize("activity", ["standing", "sitting", "lying", "walking", "running", "jumping"])
def test_heuristic_activity(activity):
    for seed in range(4):
        w, events = stream(activity, seed)
        assert w.snapshot().activity == activity, (seed, w.snapshot())
        assert not [e for e in events if e.type == "fall"]


def test_fall_detected_with_details():
    for seed in range(8):
        w, events = stream("fall", seed, tail="lying")
        falls = [e for e in events if e.type == "fall"]
        assert len(falls) == 1, seed
        d = falls[0].data
        assert falls[0].confidence >= 0.6 and d["peak_g"] > 2.3 and d["orientation_change_deg"] > 40
        assert "t_impact" in d


@pytest.mark.parametrize("activity", ["sit_down_hard", "jumping", "running"])
def test_no_false_fall(activity):
    for seed in range(8):
        _, events = stream(activity, seed)
        assert not [e for e in events if e.type == "fall"], (activity, seed)


def test_phone_drop_is_not_a_fall():
    for seed in range(5):
        _, events = stream("phone_drop", seed)
        assert [e.type for e in events] == ["device_dropped"]


def test_fall_no_recovery_and_cancel():
    s = ImuSynth(seed=3)
    samples = s.generate("walking", 5) + s.generate("fall", 1) + s.generate("lying", 35)
    w = WearableAnalyzer()
    types = []
    for i in range(0, len(samples), 12):
        types += [e.type for e in w.add(samples[i:i + 12])]
    assert types == ["fall", "fall_no_recovery"]
    # wearer pressed "I'm OK": no escalation
    w2 = WearableAnalyzer()
    s = ImuSynth(seed=3)
    samples = s.generate("walking", 5) + s.generate("fall", 1)
    for i in range(0, len(samples), 12):
        w2.add(samples[i:i + 12])
    w2.fall_acknowledged(True)
    more = s.generate("lying", 35)
    assert not [e for i in range(0, len(more), 12) for e in w2.add(more[i:i + 12])]


def test_recovery_after_fall_cancels_escalation():
    s = ImuSynth(seed=4)
    samples = s.generate("walking", 5) + s.generate("fall", 1) + s.generate("standing", 3) + s.generate("walking", 30)
    w = WearableAnalyzer()
    types = []
    for i in range(0, len(samples), 12):
        types += [e.type for e in w.add(samples[i:i + 12])]
    assert types == ["fall"]


def test_steps_and_cadence():
    s = ImuSynth(seed=5)
    samples = s.generate("walking", 20)
    w = WearableAnalyzer()
    for i in range(0, len(samples), 12):
        w.add(samples[i:i + 12])
    # ~1.9 Hz step frequency for ~18 s once walking is recognised
    assert 25 <= w.steps <= 40
    assert 95 <= w.cadence() <= 130


def test_units_autodetect_g_and_rad():
    s = ImuSynth(seed=6)
    samples = s.generate("standing", 3) + s.generate("walking", 6)
    g_samples = [{**x, "ax": x["ax"] / 9.80665, "ay": x["ay"] / 9.80665, "az": x["az"] / 9.80665} for x in samples]
    w = WearableAnalyzer()
    for i in range(0, len(g_samples), 12):
        w.add(g_samples[i:i + 12])
    assert w.acc_scale == 1.0 and w.snapshot().activity == "walking"
    assert abs(w.snapshot().acc - 9.8) < 6


def test_gap_and_out_of_order_batches():
    s = ImuSynth(seed=7)
    a = s.generate("walking", 4)
    s.t += 5.0  # reconnect gap
    b = s.generate("walking", 4)
    w = WearableAnalyzer()
    w.add(a)
    w.add(a[:20])  # stale replayed batch is ignored
    w.add(b)
    t = w.t[:w.n]
    assert np.all(np.diff(t) > 0)
    assert w.n < (8 + 1) * 50  # did not interpolate across the gap


def test_camera_role_tamper():
    s = ImuSynth(seed=8)
    w = WearableAnalyzer(role="camera")
    quiet = s.generate("standing", 5)
    assert not [e for i in range(0, len(quiet), 12) for e in w.add(quiet[i:i + 12])]
    moved = s.generate("walking", 3)
    evs = [e for i in range(0, len(moved), 12) for e in w.add(moved[i:i + 12])]
    assert [e.type for e in evs] == ["camera_moved"]


def test_export_window_for_labels():
    w, _ = stream("walking", 1)
    t1 = w.last_t
    data = w.export(t1 - 5, t1)
    assert data["acc_g"].shape[1] == 3 and 240 <= len(data["t"]) <= 252


def test_signal_helpers():
    t = np.sort(np.random.default_rng(0).uniform(0, 10, 700))
    x = np.stack([np.sin(t), np.cos(t)], 1)
    grid, y = resample(t, x)
    assert np.allclose(np.diff(grid), 0.02) and np.abs(y[:, 0] - np.sin(grid)).max() < 0.01
    feats = make_features(np.ones((300, 3)), np.zeros((300, 3)))
    assert feats.shape == (CHANNELS, 300)
    assert sliding_windows(feats).shape == (3, CHANNELS, WINDOW)
    R = random_rotation(np.random.default_rng(1))
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-5) and abs(np.linalg.det(R) - 1) < 1e-5


def test_tracker_hysteresis():
    tr = ActivityTracker()
    walk = np.full(len(LABELS), 0.01)
    walk[LABELS.index("walking")] = 0.9
    run = np.full(len(LABELS), 0.01)
    run[LABELS.index("running")] = 0.9
    for _ in range(4):
        tr.update(walk)
    assert tr.label == "walking"
    tr.update(run)
    assert tr.label == "walking"  # a single window does not flip the label
    tr.update(run)
    tr.update(run)
    assert tr.label == "running"


# ---- 2026-12-17 live review: learned HAR mixed up postures, walking vs stairs, missed running ----

def _win(kind):
    from app.ml.imu_signal import CHANNELS, TARGET_HZ, WINDOW
    t = np.arange(WINDOW) / TARGET_HZ
    x = np.zeros((CHANNELS, WINDOW), np.float32)
    x[1] = 1.0  # gravity along the phone's long axis (upright, pocket)
    amp, f = {"still": (0.0, 0.0), "walk": (0.3, 1.8), "run": (0.9, 2.8)}[kind]
    x[1] += amp * np.sin(2 * np.pi * f * t)
    x[6] = np.abs(x[1]) + np.random.default_rng(0).normal(0, 0.005, WINDOW)
    return x


def _p(**kw):
    from app.ml.imu_signal import LABELS
    p = np.full(len(LABELS), 0.01, np.float32)
    for k, v in kw.items():
        p[LABELS.index(k)] = v
    return p / p.sum()


def _top(p):
    from app.ml.imu_signal import LABELS
    return LABELS[int(np.argmax(p))]


def test_fuse_still_wearer_is_never_walking():
    from app.ml.har import HeuristicHAR, fuse
    x = _win("still")
    out = fuse(_p(walking=0.6, standing=0.3), HeuristicHAR().predict(x), x, calibrated=False)
    assert _top(out) == "standing"


def test_fuse_stairs_need_a_strong_vote():
    from app.ml.har import HeuristicHAR, fuse
    x = _win("walk")
    assert _top(fuse(_p(upstairs=0.5, walking=0.4), HeuristicHAR().predict(x), x, calibrated=False)) == "walking"
    assert _top(fuse(_p(upstairs=0.9, walking=0.05), HeuristicHAR().predict(x), x, calibrated=False)) == "upstairs"


def test_fuse_running_from_signal_energy():
    from app.ml.har import HeuristicHAR, fuse
    x = _win("run")
    assert _top(fuse(_p(walking=0.7, downstairs=0.2), HeuristicHAR().predict(x), x, calibrated=False)) == "running"


def test_fuse_posture_from_gravity_when_model_merged_still_postures():
    from app.ml.har import HeuristicHAR, fuse
    from app.ml.imu_signal import LABELS
    x = _win("still")
    x[1], x[2] = 0.0, 1.0  # phone horizontal: thigh raised
    x[6] = 1.0
    p = _p(standing=0.9)
    p[LABELS.index("sitting")] = p[LABELS.index("lying")] = 0.0
    assert _top(fuse(p, HeuristicHAR().predict(x), x, calibrated=False)) in ("sitting", "lying")
