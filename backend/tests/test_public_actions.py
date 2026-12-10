"""Public skeleton datasets -> cache -> training with the 90 % accuracy gate (small synthetic pickles)."""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

from app.ml.learning import taxonomy
from training.actions import skeletons, sources

BACKEND = Path(__file__).resolve().parents[1]

# a standing COCO-17 skeleton (pixels), roughly 300 px tall
BASE = np.array([[0, -150], [-8, -158], [8, -158], [-16, -152], [16, -152], [-35, -110], [35, -110],
                 [-45, -60], [45, -60], [-50, -15], [50, -15], [-22, 0], [22, 0], [-24, 75], [24, 75],
                 [-25, 150], [25, 150]], np.float32)


def person(kind: str, T: int, x0: float, rng) -> np.ndarray:
    """[T,17,2] sequences whose motion depends on the class, so a model can separate them."""
    t = np.arange(T) / 30.0
    seq = np.repeat(BASE[None], T, 0).copy()
    if kind == "wave":  # right wrist waves above the head
        seq[:, 10, 1] = -200 + 0 * t
        seq[:, 10, 0] = 50 + 40 * np.sin(2 * np.pi * 2 * t)
    elif kind == "fall":  # the body rotates to horizontal and drops
        ang = np.clip(t / 1.5, 0, 1) * (np.pi / 2)
        c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
        x, y = seq[..., 0], seq[..., 1] - 150
        seq[..., 0], seq[..., 1] = c * x - s * y, s * x + c * y + 150
    elif kind == "kick":
        seq[:, 16, 0] = 25 + 80 * np.abs(np.sin(2 * np.pi * 1.5 * t))
        seq[:, 16, 1] = 150 - 120 * np.abs(np.sin(2 * np.pi * 1.5 * t))
    elif kind == "walk":
        seq[..., 0] += 60 * t[:, None]
        seq[:, 15, 0] += 20 * np.sin(2 * np.pi * t)
        seq[:, 16, 0] -= 20 * np.sin(2 * np.pi * t)
    seq[..., 0] += x0
    seq[..., 1] += 300
    return seq + rng.normal(0, 1.5, seq.shape).astype(np.float32)


def fake_ntu(path: Path, clips_per_class: int = 12) -> None:
    """NTU-style pickle: A23 waving, A43 falling, A24 kicking (1 person), A51 kicking (2 people), A60 apart."""
    rng = np.random.default_rng(0)
    annos, train, val = [], [], []
    for a, kind, m in ((23, "wave", 1), (43, "fall", 1), (24, "kick", 1), (51, "kick", 2), (60, "walk", 2)):
        for k in range(clips_per_class):
            pid = 1 + k % 6
            fd = f"S001C001P{pid:03d}R001A{a:03d}_{k}"
            T = 75
            kp = np.stack([person(kind, T, 300 + 250 * j, rng) for j in range(m)])
            if m == 2 and kind == "walk":
                kp[1, :, :, 0] += np.linspace(0, 200, T)[:, None]
            annos.append({"frame_dir": fd, "label": a - 1, "total_frames": T, "img_shape": (1080, 1920),
                          "original_shape": (1080, 1920), "keypoint": kp,
                          "keypoint_score": np.full(kp.shape[:3], 0.9, np.float32)})
            (val if pid >= 5 else train).append(fd)
    with open(path, "wb") as f:
        pickle.dump({"split": {"xsub_train": train, "xsub_val": val}, "annotations": annos}, f)


def test_taxonomy_maps_only_known_labels():
    for name, table in sources.DATASETS.items():
        for key, (task, label) in table.items():
            assert label in taxonomy.labels(task), (name, key, label)
    assert len(sources.NTU) == 120
    assert len(taxonomy.labels("action")) >= 30 and len(taxonomy.labels("interaction")) >= 20
    alerts = taxonomy.default_alerts()
    assert alerts[("interaction", "knife_threat")] == "critical"
    assert ("action", "punching") not in alerts  # legacy label alerting is unchanged (rules false alarms)


def test_windows_follow_live_format(tmp_path):
    fake_ntu(tmp_path / "ntu.pkl", 3)
    data = skeletons.load_pickle(tmp_path / "ntu.pkl")
    acts = list(skeletons.iter_windows("ntu120", data, "action", windows_per_clip=2))
    assert {lab for _, lab, *_ in acts} == {"waving", "falling", "kicking"}
    w, _, split, group, _ = acts[0]
    assert w["kp"].shape[1:] == (1, 17, 3) and w["bbox"].shape[1:] == (1, 4)
    assert group.startswith("ntu120:P") and split in ("train", "test")
    pairs = list(skeletons.iter_windows("ntu120", data, "interaction"))
    assert {lab for _, lab, *_ in pairs} == {"fighting", "walking_apart"}
    assert pairs[0][0]["kp"].shape[1] == 2
    neg = skeletons.synthetic_pairs([a[0] for a in acts], 4, np.random.default_rng(0))
    assert len(neg) == 4 and neg[0]["kp"].shape[1] == 2


def test_build_cache_and_train_with_gate(tmp_path):
    fake_ntu(tmp_path / "ntu.pkl")
    cache, out = tmp_path / "cache", tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "training.actions.build_cache", "--dataset", "ntu120", "--pkl",
                        str(tmp_path / "ntu.pkl"), "--cache", str(cache), "--neg-pairs", "40"],
                       cwd=BACKEND, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    z = np.load(cache / "ntu120_action.npz")
    assert z["X"].shape[1:] == (5, 32, 17, 1) and z["X"].dtype == np.float16
    zi = np.load(cache / "ntu120_interaction.npz")
    assert "no_interaction" in set(zi["label"].tolist())

    args = [sys.executable, "-m", "training.actions.train", "--task", "action", "--cache", str(cache), "--out",
            str(out), "--device", "cpu", "--width", "small", "--epochs", "20", "--batch", "16", "--min-train", "5",
            "--min-test", "2", "--patience", "0"]
    r = subprocess.run(args + ["--min-accuracy", "0.5"], cwd=BACKEND, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    report = (out / "action" / "report.md").read_text()
    assert "PASSED" in report and "waving" in report
    from app.ml.learning.registry import get_registry

    reg = get_registry("action")
    v = reg.versions()[-1]
    assert v["holdout_kind"] == "public test split" and set(v["classes"]) == {"waving", "falling", "kicking"}
    assert reg.active_version() != v["version"]  # registered but not live without --activate
    clf = reg.load(v["version"])
    assert clf.predict_proba([skeletons.to_window(person("wave", 60, 300, np.random.default_rng(1))[None],
                                                  np.full((1, 60, 17), 0.9, np.float32), 0, 60, 30.0)]).shape == (1, 3)

    # an impossible gate: nothing registered, exit code 2
    n_before = len(reg.versions())
    r = subprocess.run(args + ["--min-accuracy", "1.01", "--resume"], cwd=BACKEND, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 2
    assert "FAILED" in (out / "action" / "report.md").read_text()
    assert len(reg.versions()) == n_before


def skeleton_text(frames: int, bodies: int, rng) -> str:
    """A .skeleton file in the NTU release format (colorX/colorY are the 6th/7th joint values)."""
    lines = [str(frames)]
    for f in range(frames):
        lines.append(str(bodies))
        for b in range(bodies):
            lines.append(f"7205{b} 0 1 1 1 1 0 0.1 0.1 2")
            lines.append("25")
            for j in range(25):
                cx, cy = 900 + 300 * b + 10 * j + f, 300 + 25 * j
                lines.append(f"0.1 0.2 3.0 250 200 {cx} {cy} 1 0 0 0 2")
    return "\n".join(lines) + "\n"


def test_ntu_raw_zip_to_cache(tmp_path):
    import zipfile

    from training.actions import ntu_raw

    rng = np.random.default_rng(0)
    z = tmp_path / "nturgbd_skeletons_s001_to_s017.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for pid, a, bodies in ((1, 43, 1), (3, 43, 1), (1, 52, 2), (3, 52, 2)):
            zf.writestr(f"nturgb+d_skeletons/S001C001P{pid:03d}R001A{a:03d}.skeleton",
                        skeleton_text(40, bodies, rng))
        zf.writestr("nturgb+d_skeletons/S001C001P002R001A050.skeleton", "0\n")  # empty file in the release
    data = ntu_raw.load([z])
    assert sorted(data["split"]["xsub_train"]) == ["S001C001P001R001A043", "S001C001P001R001A052",
                                                    "S001C001P002R001A050"]
    annos = list(data["annotations"])
    assert len(annos) == 4 and list(data["annotations"])  # re-iterable
    a = next(x for x in annos if x["frame_dir"] == "S001C001P001R001A052")
    assert a["keypoint"].shape == (2, 40, 17, 2) and a["label"] == 51
    assert a["keypoint"][0, 0, 5, 0] in (900 + 40, 1200 + 40) and a["keypoint_score"][0, 0, 5] > 0.9  # left shoulder = Kinect 4
    acts = list(skeletons.iter_windows("ntu120", data, "action"))
    pairs = list(skeletons.iter_windows("ntu120", data, "interaction"))
    assert {l for _, l, *_ in acts} == {"falling"} and {l for _, l, *_ in pairs} == {"pushing"}
    assert {s for _, _, s, *_ in acts} == {"train", "test"}


def test_resume_survives_corrupt_checkpoint(tmp_path):
    fake_ntu(tmp_path / "ntu.pkl", 6)
    cache, out = tmp_path / "cache", tmp_path / "out"
    subprocess.run([sys.executable, "-m", "training.actions.build_cache", "--dataset", "ntu120", "--pkl",
                    str(tmp_path / "ntu.pkl"), "--cache", str(cache), "--task", "action"], cwd=BACKEND, check=True,
                   capture_output=True, timeout=300)
    (out / "action").mkdir(parents=True)
    (out / "action" / "last_r0.pt").write_bytes(b"truncated by a crash")
    r = subprocess.run([sys.executable, "-m", "training.actions.train", "--task", "action", "--cache", str(cache),
                        "--out", str(out), "--device", "cpu", "--width", "small", "--epochs", "2", "--batch", "16",
                        "--min-train", "5", "--min-test", "2", "--min-accuracy", "0", "--resume"],
                       cwd=BACKEND, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "unreadable" in r.stderr and not list((out / "action").glob("*.tmp"))


def test_merge_and_keep(tmp_path):
    fake_ntu(tmp_path / "ntu.pkl", 6)
    cache, out = tmp_path / "cache", tmp_path / "out"
    subprocess.run([sys.executable, "-m", "training.actions.build_cache", "--dataset", "ntu120", "--pkl",
                    str(tmp_path / "ntu.pkl"), "--cache", str(cache), "--task", "action"], cwd=BACKEND, check=True,
                   capture_output=True, timeout=300)
    base = [sys.executable, "-m", "training.actions.train", "--task", "action", "--cache", str(cache), "--out",
            str(out), "--device", "cpu", "--width", "small", "--epochs", "1", "--batch", "16", "--min-train", "5",
            "--min-test", "2", "--min-accuracy", "0"]
    r = subprocess.run(base + ["--merge", "kicking=nonsense"], cwd=BACKEND, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "taxonomy" in r.stderr
    r = subprocess.run(base + ["--merge", "kicking=punching", "--cap", "falling=3", "--keep", "falling", "--prune-below", "1.1",
                               "--prune-rounds", "1"], cwd=BACKEND, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    import json

    meta = json.loads((out / "action" / "metrics.json").read_text())
    assert meta["merges"] == {"kicking": "punching"} and "falling" in meta["classes"]  # protected from pruning
    assert "kicking" not in meta["metrics"]["per_class"] and len(meta["rounds"]) >= 1
    assert "Round 0" in (out / "action" / "report.md").read_text()


def test_validation_split_covers_every_class():
    from training.actions.train import _split_synthetic, is_val_group

    groups = np.array(["ntu:P001"] * 5 + ["ntu:P002"] * 5 + ["ntu:P003"] * 5 + ["ntu:synthetic"] * 30)
    labels = np.array(["hug"] * 5 + ["hug"] * 5 + ["fall"] * 5 + ["no_interaction"] * 30)
    groups = _split_synthetic(groups, np.array([f"c{i}" for i in range(45)]))
    val = is_val_group(groups, 0.1, labels)
    for c in ("hug", "no_interaction"):
        assert val[labels == c].any() and not val[labels == c].all(), c


def test_per_label_event_confidence():
    from app.config import settings

    assert settings.event_min_conf("medical_distress") == 0.75
    assert settings.event_min_conf("falling") == settings.action_event_min_conf
