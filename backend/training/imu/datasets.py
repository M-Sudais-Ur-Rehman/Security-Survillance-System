"""Loaders for public wearable HAR / fall datasets -> canonical segments.

Every loader yields Segment(acc_g [N,3], gyro_rad [N,3] | None, hz, label, subject, source) with the
label already mapped onto app.ml.imu_signal.LABELS. Download the datasets yourself (licences differ)
and point --data at a folder containing any of:

  UCI HAR Dataset/                  UCI-HAR (Anguita et al. 2013), waist phone, 50 Hz, acc+gyro
      https://archive.ics.uci.edu/dataset/240
  WISDM_ar_v1.1/WISDM_ar_v1.1_raw.txt   WISDM v1.1, pocket phone, 20 Hz, acc only
      https://www.cis.fordham.edu/wisdm/dataset.php
  KU-HAR/1.Raw_time_domian_data/    KU-HAR (Sikder & Nahid 2021), waist phone, 100 Hz, acc+gyro
      https://data.mendeley.com/datasets/45f952y38r
  SisFall_dataset/SA01/...          SisFall (Sucerquia et al. 2017), waist device, 200 Hz, falls + ADLs
      http://sistemic.udea.edu.co/en/research/projects/english-falls/
  MobiAct_Dataset_v2.0/Annotated Data/   MobiAct v2 (Vavoulas et al.), pocket phone, falls + ADLs
      https://bmi.hmu.gr/the-mobifall-and-mobiact-datasets-2/
  imu_dataset/<label>/*.npz         our own recordings (wearable page / operator feedback)

Missing datasets are skipped, so any subset works.
"""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

log = logging.getLogger(__name__)
G = 9.80665


@dataclass
class Segment:
    acc_g: np.ndarray
    gyro_rad: np.ndarray | None
    hz: float
    label: str
    subject: str
    source: str
    peak_index: int | None = None  # for falls: index of the impact


# ---------------------------------------------------------------- UCI-HAR
UCI_LABELS = {1: "walking", 2: "upstairs", 3: "downstairs", 4: "sitting", 5: "standing", 6: "lying"}


def load_uci_har(root: Path) -> Iterator[Segment]:
    base = next((p for p in [root / "UCI HAR Dataset", root / "UCI-HAR", root] if (p / "train").exists()), None)
    if base is None:
        return
    for split in ("train", "test"):
        sig = base / split / "Inertial Signals"
        ax, ay, az = (np.loadtxt(sig / f"total_acc_{a}_{split}.txt") for a in "xyz")
        gx, gy, gz = (np.loadtxt(sig / f"body_gyro_{a}_{split}.txt") for a in "xyz")
        y = np.loadtxt(base / split / f"y_{split}.txt", dtype=int)
        subj = np.loadtxt(base / split / f"subject_{split}.txt", dtype=int)
        # windows overlap by 50 %: stitch consecutive windows of the same subject+label back into runs
        run_a, run_g, prev = [], [], None
        for i in range(len(y)):
            key = (subj[i], y[i])
            a = np.stack([ax[i], ay[i], az[i]], 1)
            g = np.stack([gx[i], gy[i], gz[i]], 1)
            if key != prev and run_a:
                yield Segment(np.concatenate(run_a), np.concatenate(run_g), 50.0, UCI_LABELS[prev[1]], f"uci{prev[0]}", "uci")
                run_a, run_g = [], []
            run_a.append(a if not run_a else a[64:])
            run_g.append(g if not run_g else g[64:])
            prev = key
        if run_a:
            yield Segment(np.concatenate(run_a), np.concatenate(run_g), 50.0, UCI_LABELS[prev[1]], f"uci{prev[0]}", "uci")


# ---------------------------------------------------------------- WISDM v1.1
WISDM_LABELS = {"Walking": "walking", "Jogging": "running", "Upstairs": "upstairs", "Downstairs": "downstairs",
                "Sitting": "sitting", "Standing": "standing"}


def load_wisdm(root: Path) -> Iterator[Segment]:
    f = next(iter(sorted(root.glob("**/WISDM_ar_v1.1_raw.txt"))), None)
    if f is None:
        return
    rows: list[tuple[str, str, float, float, float]] = []
    for line in f.read_text(errors="ignore").replace(";", "\n").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6 or parts[1] not in WISDM_LABELS:
            continue
        try:
            rows.append((parts[0], parts[1], float(parts[3]), float(parts[4]), float(parts[5])))
        except ValueError:
            continue
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i][:2] != rows[start][:2]:
            seg = np.array([r[2:] for r in rows[start:i]]) / G
            if len(seg) >= 64:
                yield Segment(seg, None, 20.0, WISDM_LABELS[rows[start][1]], f"wisdm{rows[start][0]}", "wisdm")
            start = i


# ---------------------------------------------------------------- KU-HAR
KUHAR_LABELS = {0: "standing", 1: "sitting", 2: "sitting", 3: "standing", 5: "lying", 8: "jumping", 11: "walking",
                12: "walking", 13: "walking", 14: "running", 15: "upstairs", 16: "downstairs"}


def load_kuhar(root: Path) -> Iterator[Segment]:
    base = next(iter(sorted(root.glob("**/1.Raw_time_domian_data"))), None) or next(
        iter(sorted(root.glob("**/1.Raw_time_domain_data"))), None)
    if base is None:
        return
    for folder in sorted(base.iterdir()):
        m = re.match(r"(\d+)\.", folder.name)
        if not m or int(m.group(1)) not in KUHAR_LABELS:
            continue
        label = KUHAR_LABELS[int(m.group(1))]
        for f in sorted(folder.glob("*.csv")):
            try:
                d = np.loadtxt(f, delimiter=",")
            except ValueError:
                continue
            if d.ndim != 2 or d.shape[1] < 8 or len(d) < 128:
                continue
            # columns: acc time, ax, ay, az (m/s^2), gyro time, gx, gy, gz (rad/s); 100 Hz
            subject = f.stem.split("_")[0]
            yield Segment(d[:, 1:4] / G, d[:, 5:8], 100.0, label, f"kuhar{subject}", "kuhar")


# ---------------------------------------------------------------- SisFall
SISFALL_ADL = {"D01": "walking", "D02": "walking", "D03": "running", "D04": "running"}


def load_sisfall(root: Path) -> Iterator[Segment]:
    files = sorted(root.glob("**/S[AE][0-9][0-9]/*.txt"))
    for f in files:
        code = f.stem.split("_")[0]
        if not (code.startswith("F") or code in SISFALL_ADL):
            continue
        try:
            d = np.array([[float(v) for v in line.strip().rstrip(";").split(",")[:6]]
                          for line in f.read_text().splitlines() if line.strip()])
        except ValueError:
            continue
        if len(d) < 256:
            continue
        acc = d[:, 0:3] * (2 * 16) / 2 ** 13  # ADXL345 +-16 g, 13 bit
        gyro = np.radians(d[:, 3:6] * (2 * 2000) / 2 ** 16)  # ITG3200 +-2000 deg/s, 16 bit
        subject = f.parent.name
        if code.startswith("F"):
            peak = int(np.argmax(np.linalg.norm(acc, axis=1)))
            yield Segment(acc, gyro, 200.0, "fall", f"sisfall{subject}", "sisfall", peak_index=peak)
        else:
            yield Segment(acc, gyro, 200.0, SISFALL_ADL[code], f"sisfall{subject}", "sisfall")


# ---------------------------------------------------------------- MobiAct v2
MOBIACT_LABELS = {"STD": "standing", "WAL": "walking", "JOG": "running", "JUM": "jumping", "STU": "upstairs",
                  "STN": "downstairs", "SIT": "sitting", "LYI": "lying",
                  "FOL": "fall", "FKL": "fall", "BSC": "fall", "SDL": "fall"}


def load_mobiact(root: Path) -> Iterator[Segment]:
    base = next(iter(sorted(root.glob("**/Annotated Data"))), None)
    if base is None:
        return
    for f in sorted(base.glob("*/*_annotated.csv")):
        with f.open() as fh:
            rows = list(csv.DictReader(fh))
        if len(rows) < 64:
            continue
        t = np.array([float(r["timestamp"]) for r in rows]) / 1e9
        acc = np.array([[float(r["acc_x"]), float(r["acc_y"]), float(r["acc_z"])] for r in rows]) / G
        gyr = np.array([[float(r["gyro_x"]), float(r["gyro_y"]), float(r["gyro_z"])] for r in rows])
        labels = [r["label"] for r in rows]
        hz = 1.0 / max(np.median(np.diff(t)), 1e-3)
        subject = f.stem.split("_")[1]
        start = 0
        for i in range(1, len(rows) + 1):
            if i == len(rows) or labels[i] != labels[start]:
                lbl = MOBIACT_LABELS.get(labels[start])
                if lbl and i - start >= (8 if lbl == "fall" else 64):
                    lo, hi = (max(0, start - 200), i + 200) if lbl == "fall" else (start, i)  # falls: keep context
                    a, g = acc[lo:hi], gyr[lo:hi]
                    peak = int(np.argmax(np.linalg.norm(a, axis=1))) if lbl == "fall" else None
                    yield Segment(a, g, float(hz), lbl, f"mobiact{subject}", "mobiact", peak)
                start = i


# ---------------------------------------------------------------- our own recordings
def load_local(root: Path) -> Iterator[Segment]:
    base = root if root.name == "imu_dataset" else root / "imu_dataset"
    for f in sorted(base.glob("*/*.npz")):
        d = np.load(f)
        label = str(d["label"])
        if label == "other":
            continue
        acc = d["acc_g"]
        peak = int(np.argmax(np.linalg.norm(acc, axis=1))) if label == "fall" else None
        yield Segment(acc, d["gyro_rad_s"], float(d["hz"]), label, f"local-{f.stem.split('_')[0]}", "local", peak)


# ---------------------------------------------------------------- synthetic (smoke tests only)
def load_synthetic(n_subjects: int = 12, seconds: float = 30.0) -> Iterator[Segment]:
    from app.sim.imu_synth import ImuSynth
    acts = ["standing", "sitting", "lying", "walking", "running", "upstairs", "downstairs", "jumping"]
    for subj in range(n_subjects):
        s = ImuSynth(seed=subj, hz=50.0, jitter_ms=0)
        for a in acts:
            smp = s.generate(a, seconds)
            yield _from_samples(smp, a, f"syn{subj}")
        for k in range(6):
            smp = s.generate("fall", 1)
            seg = _from_samples(smp, "fall", f"syn{subj}")
            seg.peak_index = int(np.argmax(np.linalg.norm(seg.acc_g, axis=1)))
            yield seg


def _from_samples(smp: list[dict], label: str, subject: str) -> Segment:
    acc = np.array([[s["ax"], s["ay"], s["az"]] for s in smp]) / G
    gyr = np.radians(np.array([[s["gx"], s["gy"], s["gz"]] for s in smp]))
    return Segment(acc, gyr, 50.0, label, subject, "synthetic")


LOADERS = {"uci": load_uci_har, "wisdm": load_wisdm, "kuhar": load_kuhar, "sisfall": load_sisfall,
           "mobiact": load_mobiact, "local": load_local}


def load_all(root: Path, names: list[str] | None = None) -> list[Segment]:
    segs: list[Segment] = []
    for name, fn in LOADERS.items():
        if names and name not in names:
            continue
        try:
            got = list(fn(root))
        except Exception:
            log.exception("failed to load %s", name)
            got = []
        log.info("%-8s %5d segments", name, len(got))
        segs += got
    return segs
