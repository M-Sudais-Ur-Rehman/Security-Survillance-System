"""PAMAP2, WISDM 2019 and UP-Fall loaders on tiny files in each dataset's real layout, plus the HAR accuracy gate."""
import subprocess
import sys
from pathlib import Path

import numpy as np

from app.ml.imu_signal import LABELS
from training.imu.datasets import load_kuhar, load_pamap2, load_upfall, load_wisdm2019

BACKEND = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)


def test_labels_extended_at_the_end():
    assert LABELS[:9] == ["standing", "sitting", "lying", "walking", "running", "upstairs", "downstairs", "jumping",
                          "fall"]
    assert {"cycling", "picking_up", "getting_up"} <= set(LABELS)


def test_pamap2(tmp_path):
    d = tmp_path / "PAMAP2_Dataset" / "Protocol"
    d.mkdir(parents=True)
    n = 600
    rows = np.zeros((n, 54))
    rows[:, 0] = np.arange(n) / 100
    rows[:300, 1], rows[300:, 1] = 6, 0  # cycling, then transient (ignored)
    rows[:, 21:24] = [0, 9.81, 0]  # chest acc (m/s^2)
    rows[5, 21] = np.nan  # dropped packet
    np.savetxt(d / "subject101.dat", rows)
    segs = list(load_pamap2(tmp_path))
    assert [(s.label, s.subject, len(s.acc_g)) for s in segs] == [("cycling", "pamap101", 299)]
    assert abs(segs[0].acc_g[0, 1] - 1.0) < 0.01


def test_wisdm2019(tmp_path):
    a = tmp_path / "wisdm-dataset" / "raw" / "phone" / "accel"
    g = tmp_path / "wisdm-dataset" / "raw" / "phone" / "gyro"
    a.mkdir(parents=True), g.mkdir(parents=True)
    ts = 1_000_000_000 + np.arange(200) * 50_000_000  # 20 Hz in ns
    (a / "data_1600_accel_phone.txt").write_text("\n".join(f"1600,A,{t},0.1,9.8,0.2;" for t in ts) + "\n" +
                                                   "\n".join(f"1600,F,{t},0,9.8,0;" for t in ts))
    (g / "data_1600_gyro_phone.txt").write_text("\n".join(f"1600,A,{t + 3_000_000},0.5,0,0;" for t in ts))
    segs = list(load_wisdm2019(tmp_path))
    assert [(s.label, s.subject) for s in segs] == [("walking", "wisdm19-1600")]  # F (typing) is not used
    assert segs[0].gyro_rad is not None and abs(segs[0].gyro_rad[0, 0] - 0.5) < 1e-6


def test_upfall(tmp_path):
    d = tmp_path / "UP-Fall"
    d.mkdir()
    top = ["TimeStamps", "BeltAccelerometer", "", "", "BeltAngularVelocity", "", "", "Subject", "Activity", "Trial", "Tag"]
    sub = ["Time", "x-axis (g)", "y-axis (g)", "z-axis (g)", "x (deg/s)", "y (deg/s)", "z (deg/s)", "", "", "", ""]
    lines = [",".join(top), ",".join(sub)]
    for act in (1, 6):
        for i in range(60):
            az = 3.0 if (act == 1 and i == 30) else 1.0
            lines.append(f"2018-07-04T12:04:{10 + i // 20:02d}.{(i % 20) * 50000:06d},0,0,{az},90,0,0,1,{act},1,{act}")
    (d / "CompleteDataSet.csv").write_text("\n".join(lines))
    segs = list(load_upfall(tmp_path))
    assert [s.label for s in segs] == ["fall", "walking"]
    assert segs[0].peak_index == 30 and abs(segs[0].hz - 20) < 0.5
    assert abs(segs[0].gyro_rad[0, 0] - np.pi / 2) < 1e-6


def test_kuhar_new_classes(tmp_path):
    base = tmp_path / "KU-HAR" / "1.Raw_time_domian_data"
    for name in ("6.Lay-stand", "7.Pick"):
        (base / name).mkdir(parents=True)
        np.savetxt(base / name / "1001_x.csv", rng.normal(size=(200, 8)), delimiter=",")
    assert sorted(s.label for s in load_kuhar(tmp_path)) == ["getting_up", "picking_up"]


def test_har_gate_rejects_below_threshold(tmp_path):
    """A model that cannot reach the gate is not installed (synthetic data bypasses the gate, so use a
    real-format dataset with random labels: accuracy stays near chance)."""
    d = tmp_path / "data" / "PAMAP2_Dataset" / "Protocol"
    d.mkdir(parents=True)
    for s in range(4):
        n = 3000
        rows = np.zeros((n, 54))
        rows[:, 1] = np.repeat([1, 4, 6], n // 3)
        rows[:, 21:24] = rng.normal(0, 3, (n, 3))
        rows[:, 27:30] = rng.normal(0, 1, (n, 3))
        np.savetxt(d / f"subject10{s}.dat", rows)
    out = tmp_path / "har"
    r = subprocess.run([sys.executable, "-m", "training.imu.train_har", "--data", str(tmp_path / "data"),
                        "--datasets", "pamap2", "--epochs", "1", "--out", str(out), "--device", "cpu"],
                       cwd=BACKEND, capture_output=True, text=True, timeout=600)
    assert r.returncode == 2, r.stderr[-2000:]
    assert not (out / "har_tcn.onnx").exists() and (out / "rejected" / "har_tcn.onnx").exists()
    assert "FAILED" in (out / "rejected" / "report.md").read_text()


def test_split_still_uses_calibrated_posture():
    from app.ml.imu import split_still

    p = np.full(len(LABELS), 0.0, np.float32)
    p[LABELS.index("standing")] = 0.7
    p[LABELS.index("walking")] = 0.3
    q = split_still(p, "lying")
    assert q[LABELS.index("lying")] == np.float32(0.7) and q[LABELS.index("standing")] == 0
    assert abs(q.sum() - 1) < 1e-6


def test_har_merge_static_flag(tmp_path):
    import json

    out = tmp_path / "har"
    r = subprocess.run([sys.executable, "-m", "training.imu.train_har", "--synthetic", "--epochs", "1", "--out",
                        str(out), "--device", "cpu", "--merge-static"], cwd=BACKEND, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    meta = json.loads((out / "har_tcn.json").read_text())
    assert meta["static_merged"] and meta["metrics"]["per_class"]["sitting"]["support"] == 0
