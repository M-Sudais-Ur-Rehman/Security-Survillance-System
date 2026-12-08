"""Dataset loaders on small files in each public dataset's format, and a training smoke test."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from app.ml.imu_signal import LABELS
from training.imu.datasets import load_kuhar, load_local, load_mobiact, load_sisfall, load_uci_har, load_wisdm
from training.imu.windows import augment, build

BACKEND = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)


def test_uci_har(tmp_path):
    for split, n in (("train", 4), ("test", 2)):
        sig = tmp_path / "UCI HAR Dataset" / split / "Inertial Signals"
        sig.mkdir(parents=True)
        for a in "xyz":
            np.savetxt(sig / f"total_acc_{a}_{split}.txt", rng.normal(size=(n, 128)))
            np.savetxt(sig / f"body_gyro_{a}_{split}.txt", rng.normal(size=(n, 128)))
        np.savetxt(tmp_path / "UCI HAR Dataset" / split / f"y_{split}.txt", [1] * (n // 2) + [6] * (n - n // 2), fmt="%d")
        np.savetxt(tmp_path / "UCI HAR Dataset" / split / f"subject_{split}.txt", [1] * n, fmt="%d")
    segs = list(load_uci_har(tmp_path))
    assert [s.label for s in segs] == ["walking", "lying", "walking", "lying"]
    assert len(segs[0].acc_g) == 128 + 64  # two 50 %-overlapping windows stitched


def test_wisdm(tmp_path):
    d = tmp_path / "WISDM_ar_v1.1"
    d.mkdir()
    lines = [f"33,Jogging,{i},0.5,9.8,1.0;" for i in range(100)] + [f"33,Sitting,{i},0.1,2.0,9.6;" for i in range(80)]
    (d / "WISDM_ar_v1.1_raw.txt").write_text("\n".join(lines))
    segs = list(load_wisdm(tmp_path))
    assert [(s.label, len(s.acc_g), s.gyro_rad) for s in segs] == [("running", 100, None), ("sitting", 80, None)]
    assert abs(np.linalg.norm(segs[0].acc_g[0]) - 1.01) < 0.05


def test_kuhar(tmp_path):
    d = tmp_path / "KU-HAR" / "1.Raw_time_domian_data" / "14.Run"
    d.mkdir(parents=True)
    np.savetxt(d / "1001_C_1.csv", rng.normal(size=(300, 8)), delimiter=",")
    segs = list(load_kuhar(tmp_path))
    assert segs[0].label == "running" and segs[0].hz == 100


def test_sisfall(tmp_path):
    d = tmp_path / "SisFall_dataset" / "SA01"
    d.mkdir(parents=True)
    rows = rng.integers(-300, 300, size=(400, 9))
    rows[200, 0] = 4000  # impact
    (d / "F01_SA01_R01.txt").write_text("\n".join(",".join(map(str, r)) + ";" for r in rows))
    (d / "D01_SA01_R01.txt").write_text("\n".join(",".join(map(str, r)) + ";" for r in rows))
    (d / "D10_SA01_R01.txt").write_text("\n".join(",".join(map(str, r)) + ";" for r in rows))
    segs = sorted(load_sisfall(tmp_path), key=lambda s: s.label)
    assert [s.label for s in segs] == ["fall", "walking"] and segs[0].peak_index == 200


def test_mobiact(tmp_path):
    d = tmp_path / "MobiAct_Dataset_v2.0" / "Annotated Data" / "FOL"
    d.mkdir(parents=True)
    hdr = "timestamp,rel_time,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z,azimuth,pitch,roll,label"
    rows = [f"{i * 10_000_000},{i / 100},0,9.8,0,0,0,0,0,0,0,{'STD' if i < 300 else 'FOL' if i < 380 else 'LYI'}"
            for i in range(600)]
    (d / "FOL_1_1_annotated.csv").write_text(hdr + "\n" + "\n".join(rows))
    labels = [s.label for s in load_mobiact(tmp_path)]
    assert labels == ["standing", "fall", "lying"]


def test_local_and_windows(tmp_path):
    d = tmp_path / "imu_dataset" / "walking"
    d.mkdir(parents=True)
    np.savez(d / "dev1_x.npz", label=np.array("walking"), t=np.arange(500) / 50, acc_g=rng.normal(size=(500, 3)),
             gyro_rad_s=rng.normal(size=(500, 3)), hz=np.array(50.0))
    segs = list(load_local(tmp_path))
    data = build(segs)
    assert data["x"].shape == (6, 8, 128) and set(data["y"]) == {3}
    aug = augment(data["x"], rng)
    assert aug.shape == data["x"].shape
    assert np.allclose(aug[:, 6], np.linalg.norm(aug[:, :3], axis=1))


def test_train_smoke_and_onnx(tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / "har"
    r = subprocess.run([sys.executable, "-m", "training.imu.train_har", "--synthetic", "--epochs", "1", "--out", str(out)],
                       cwd=BACKEND, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    from app.ml.har import OnnxHAR
    m = OnnxHAR(out / "har_tcn.onnx")
    p = m.predict(np.zeros((8, 128), np.float32))
    assert p.shape == (len(LABELS),) and abs(p.sum() - 1) < 1e-4
