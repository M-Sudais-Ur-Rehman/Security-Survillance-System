"""CHAD import: normal CCTV windows become training data; anomalous moments are skipped."""
import pickle

import numpy as np

from training.actions import chad


def _person(cx, top=100.0, h=200.0):
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    k[:, 0] = cx
    k[0, 1] = top + 0.05 * h
    k[5:7, 1] = top + 0.2 * h
    k[11:13, 1] = top + 0.55 * h
    k[13:15, 1] = top + 0.82 * h
    k[15:17, 1] = top + h
    k[9:11, 1] = top + 0.6 * h
    return [np.array([cx - h / 4, top, h / 2, h], np.float32), k]


def _write(root, name, frames, walk_speed, anomalous=None):
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    (root / "anomaly_labels").mkdir(exist_ok=True)
    ann = {f: {7: _person(100 + walk_speed * f)} for f in range(frames)}
    with open(root / "annotations" / f"{name}.pkl", "wb") as fh:
        pickle.dump(ann, fh)
    lab = np.zeros(frames, np.int64)
    if anomalous:
        lab[anomalous[0]:anomalous[1]] = 1
    np.save(root / "anomaly_labels" / f"{name}.npy", lab)


def test_chad_normal_windows_get_rule_labels_and_anomalies_are_skipped(tmp_path):
    root = tmp_path / "CHAD_Meta"
    _write(root, "1_001_0", 300, walk_speed=4.0)                 # walking ~0.6 body heights/s at 30 fps
    _write(root, "2_002_0", 300, walk_speed=0.0)                 # standing
    _write(root, "3_003_1", 300, walk_speed=0.0, anomalous=(0, 300))  # anomalous throughout: nothing kept
    (root / "splits").mkdir()
    (root / "splits" / "train_split_2.txt").write_text("1_001_0.mp4\n3_003_1.mp4\n")
    (root / "splits" / "test_split_2.txt").write_text("2_002_0.mp4\n")
    out = chad.build_cache(root, tmp_path / "cache")
    d = np.load(out)
    labels = dict(zip(d["clip"], d["label"]))
    assert set(d["clip"]) == {"1_001_0", "2_002_0"}
    assert labels["1_001_0"] == "walking" and labels["2_002_0"] == "standing"
    assert set(d["split"][d["clip"] == "2_002_0"]) == {"test"}
    assert d["X"].shape[1:] == (5, 32, 17, 1)
