"""Regression tests for false alarms found in the integration end-to-end run (2026-12-03)."""
import numpy as np
import pytest

from app.ml.actions import ActionRecognizer
from app.ml.imu import WearableAnalyzer
from app.ml.interaction import InteractionDetector
from app.ml.types import Detection
from app.sim.imu_synth import ImuSynth


def person(tid, x, y=300.0, h=200.0, action=None):
    d = Detection(tid, (x - h / 4, y - h / 2, x + h / 4, y + h / 2), 0.9, None)
    d.action = action
    return d


def run(frames, fps=10.0):
    det = InteractionDetector()
    out = []
    for i, dets in enumerate(frames):
        out += det(dets, 1000.0 + i / fps)
    return [e.type for e in out]


def test_passers_by_both_running_is_not_a_fight():
    # two people run past each other in opposite directions: close for only ~0.4 s
    frames = [[person(1, 100 + 30 * i, action="running"), person(2, 700 - 30 * i, action="running")] for i in range(20)]
    assert "fight" not in run(frames)


def test_running_side_by_side_is_not_a_fight():
    frames = [[person(1, 100 + 30 * i, action="running"), person(2, 160 + 30 * i, action="running")] for i in range(30)]
    assert "fight" not in run(frames)


def test_people_at_different_depths_are_not_interacting():
    # small (far) and big (near) box overlapping in the image only
    frames = [[person(1, 300, h=80, action="punching"), person(2, 320, h=240, action="standing")] for _ in range(30)]
    assert not {"fight", "interaction"} & set(run(frames))


def test_sustained_punching_is_a_fight():
    frames = [[person(1, 300, action="punching" if i % 5 else "standing"), person(2, 380, action="standing")]
              for i in range(20)]
    assert "fight" in run(frames)


def test_single_frame_punch_is_not_a_fight():
    frames = [[person(1, 300, action="punching" if i == 5 else "standing"), person(2, 380)] for i in range(20)]
    assert "fight" not in run(frames)


def _kp(cx, cy, h, wrist_dx=0.0):
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, 0], k[:, 1] = cx, cy
    k[5:7, 1] = k[11:13, 1] = cy  # shoulders / hips
    k[5, 1] = k[6, 1] = cy - h * 0.3
    k[15:17, 1] = cy + h * 0.45  # ankles
    k[9:11, 0] = cx + wrist_dx
    k[0, 1] = cy - h * 0.45
    return k


def test_wrist_jitter_and_walking_are_not_punching():
    rec = ActionRecognizer()
    labels = []
    for i in range(30):
        cx = 100 + 8 * i  # walking: whole body (incl. wrists) moves
        jitter = 25.0 if i == 12 else 0.0  # one-frame keypoint glitch
        d = Detection(1, (cx - 50, 200, cx + 50, 400), 0.9, _kp(cx, 300, 200, jitter))
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    assert "punching" not in labels


@pytest.mark.parametrize("seed", range(6))
def test_wearable_lying_after_fall_is_not_sitting(seed):
    s = ImuSynth(seed=seed)
    w = WearableAnalyzer()
    samples = s.generate("standing", 3) + s.generate("walking", 10) + s.generate("fall", 1) + s.generate("lying", 15)
    for i in range(0, len(samples), 12):
        w.add(samples[i:i + 12])
    assert w.snapshot().activity == "lying"


@pytest.mark.parametrize("seed", range(4))
def test_wearable_sitting_after_hard_sit_down(seed):
    s = ImuSynth(seed=seed)
    w = WearableAnalyzer()
    samples = s.generate("walking", 10) + s.generate("sit_down_hard", 1) + s.generate("sitting", 15)
    for i in range(0, len(samples), 12):
        w.add(samples[i:i + 12])
    assert w.snapshot().activity == "sitting"
