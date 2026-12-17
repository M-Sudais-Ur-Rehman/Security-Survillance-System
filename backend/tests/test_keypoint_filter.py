"""Keypoint pre-processing: jitter smoothing and short gap filling (app/ml/keypoint_filter.py)."""
import numpy as np

from app.ml.keypoint_filter import KeypointFilter
from app.ml.types import Detection


def _kp(rng, jitter=4.0):
    k = np.zeros((17, 3), np.float32)
    k[:, 0] = np.linspace(180, 220, 17)
    k[:, 1] = np.linspace(100, 400, 17)
    k[:, :2] += rng.normal(0, jitter, (17, 2))
    k[:, 2] = 0.9
    return k


def test_still_person_jitter_is_reduced():
    rng = np.random.default_rng(0)
    f = KeypointFilter()
    raw, out = [], []
    for i in range(40):
        k = _kp(rng)
        raw.append(k[:, :2].copy())
        d = Detection(1, (150, 90, 250, 410), 0.9, k)
        f([d], 1000 + i / 8)
        out.append(d.keypoints[:, :2].copy())
    assert np.std(np.diff(out[10:], axis=0)) < 0.5 * np.std(np.diff(raw[10:], axis=0))


def test_flickering_knee_is_filled_briefly_then_dropped():
    rng = np.random.default_rng(1)
    f = KeypointFilter()
    for i in range(10):
        d = Detection(1, (150, 90, 250, 410), 0.9, _kp(rng, 0.5))
        f([d], 1000 + i / 8)
    k = _kp(rng, 0.5); k[13, 2] = 0.1  # knee lost for a frame
    d = Detection(1, (150, 90, 250, 410), 0.9, k)
    f([d], 1000 + 10 / 8)
    assert d.keypoints[13, 2] >= 0.4 and abs(d.keypoints[13, 1] - 400 * 13 / 16 - 100 * 3 / 16) < 30
    for i in range(11, 20):  # still lost after GAP_SECONDS: no longer invented
        k = _kp(rng, 0.5); k[13, 2] = 0.1
        d = Detection(1, (150, 90, 250, 410), 0.9, k)
        f([d], 1000 + i / 8)
    assert d.keypoints[13, 2] < 0.4
