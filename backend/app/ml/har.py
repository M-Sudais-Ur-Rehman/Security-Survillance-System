"""Wearable human-activity recognition (HAR) on 2.56 s IMU windows.

Two interchangeable back-ends with the same output (probabilities over imu_signal.LABELS):

* OnnxHAR      : the learned model trained by training/imu/train_har.py on public datasets
                 (UCI-HAR, WISDM, KU-HAR, MobiAct, SisFall) plus our own labelled recordings.
                 Loaded from MODELS_DIR/har/har_tcn.onnx with its har_tcn.json metadata.
* HeuristicHAR : signal-processing fallback used until a model is trained. Motion energy and
                 step cadence separate still / walking / running; posture comes from the angle
                 between gravity and an "upright" reference that self-calibrates while walking
                 (people walk upright, whatever way the phone sits in the pocket).

ActivityTracker smooths per-window probabilities over time and adds hysteresis so the label
shown on the dashboard does not flicker.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .imu_signal import CHANNELS, LABELS, STATIC, TARGET_HZ, WINDOW, angle_deg, dominant_freq, gravity_vector

log = logging.getLogger(__name__)
CALIB_MAX_G = 2.2      # windows with impacts above this (|a| in g) never update the posture calibration
CALIB_MAX_TILT = 30.0  # degrees: walking must be near the known upright direction to refine it


def _soft(label_scores: dict[str, float]) -> np.ndarray:
    p = np.full(len(LABELS), 0.01, np.float32)
    for k, v in label_scores.items():
        p[LABELS.index(k)] += v
    return p / p.sum()


class HeuristicHAR:
    name = "heuristic"

    def __init__(self) -> None:
        self.upright: np.ndarray | None = None  # gravity direction while walking (device axes)
        self.lateral: np.ndarray | None = None  # leg-swing (pitch) axis while walking (device axes)
        self.walk_streak = 0  # consecutive walking windows (calibration only from sustained walking)

    def posture(self, g: np.ndarray) -> tuple[str, float]:
        """Posture from gravity direction.

        A thigh/pocket sensor cannot tell sitting from lying on the back (the thigh is horizontal in
        both), so after calibration we use the swing axis learnt while walking: rotation about it
        (thigh raised) = sitting, a tilted swing axis (rolled onto a side) or inversion = lying.
        """
        if self.upright is None:  # uncalibrated: assume the phone's long (y) axis is roughly vertical
            ang = min(angle_deg(g, np.array([0, 1.0, 0])), angle_deg(g, np.array([0, -1.0, 0])))
            return ("standing" if ang < 35 else "sitting" if ang < 65 else "lying"), ang
        ang = angle_deg(g, self.upright)
        if ang < 35:
            return "standing", ang
        if self.lateral is not None:
            roll = abs(90.0 - angle_deg(g, self.lateral))  # 0 when the swing axis is horizontal
            if roll > 45 or ang > 120:
                return "lying", ang
            return "sitting", ang
        return ("sitting" if ang < 65 else "lying"), ang

    def predict(self, x: np.ndarray) -> np.ndarray:
        """x: [CHANNELS, WINDOW] -> probabilities [len(LABELS)]"""
        acc = x[0:3].T
        svm = x[6]
        gyr = x[7]
        std = float(np.std(svm))
        gmean = float(np.mean(gyr))
        g = gravity_vector(acc)
        if not (1.2 <= dominant_freq(svm, TARGET_HZ)[0] <= 2.6 and std > 0.08):
            self.walk_streak = 0
        if std < 0.06 and gmean < 0.4:
            label, _ = self.posture(g)
            return _soft({label: 0.9})
        f, share = dominant_freq(svm, TARGET_HZ)
        if std > 0.55 or (f > 2.3 and std > 0.35):
            if float(np.min(svm)) < 0.25 and float(np.max(svm)) > 2.0 and f < 2.3:
                return _soft({"jumping": 0.6, "running": 0.3})
            return _soft({"running": 0.85})
        if 1.2 <= f <= 2.6 and std > 0.08:
            # walking upright: refine the "upright" reference for later posture estimates. Only from
            # clean, sustained walking: a fall or stumble also looks rhythmic for one window, and its
            # rotation would corrupt the reference (lying was then reported as sitting).
            self.walk_streak += 1
            clean = float(np.max(svm)) < CALIB_MAX_G and self.walk_streak >= 2 and (
                self.upright is None or angle_deg(g, self.upright) < CALIB_MAX_TILT)
            if not clean:
                return _soft({"walking": 0.85})
            self.upright = g if self.upright is None else _unit(0.9 * self.upright + 0.1 * g)
            gyr = x[3:6].T
            if float(np.mean(np.linalg.norm(gyr, axis=1))) > 0.2:
                w, v = np.linalg.eigh(np.cov(gyr.T))
                ax = v[:, int(np.argmax(w))]
                if self.lateral is None:
                    self.lateral = ax
                else:
                    ax = ax if float(np.dot(ax, self.lateral)) >= 0 else -ax
                    self.lateral = _unit(0.8 * self.lateral + 0.2 * ax)
            return _soft({"walking": 0.85})
        label, _ = self.posture(g)
        return _soft({label: 0.5, "walking": 0.3})


MOVING_GAIT = ("walking", "upstairs", "downstairs")
STAIRS_MIN_P = 0.7  # share of the gait probability the model must give a stairs class before we show it


def fuse(p_model: np.ndarray, p_heur: np.ndarray, x: np.ndarray, calibrated: bool) -> np.ndarray:
    """Combine the learned HAR model with the physics of the signal.

    The model was trained on lab datasets (phones on the waist or in a pocket) and on a real wearer it mixed up
    the three postures, swapped walking for stairs and rarely said running. The signal itself settles the coarse
    question reliably: is the wearer still, stepping or running? The model then only chooses within that group:

    * still  -> standing / sitting / lying. Posture from calibrated gravity (learnt while walking) is trusted more
                than the model; before calibration the model leads.
    * running (high energy, fast cadence) -> running.
    * stepping -> walking unless the model is clearly sure of stairs (no barometer: stairs are guessed from the
                  gait shape only, so they need a strong vote).
    The fall probability always comes from the model (the dedicated fall detector decides alerts).
    """
    idx = {lbl: i for i, lbl in enumerate(LABELS)}
    svm = x[6]
    std = float(np.std(svm))
    f, _ = dominant_freq(svm, TARGET_HZ)
    out = np.full(len(LABELS), 0.01, np.float32)
    fall = float(p_model[idx["fall"]])

    def group(labels: tuple[str, ...], p: np.ndarray) -> np.ndarray:
        g = np.array([p[idx[lbl]] for lbl in labels], np.float32)
        return g / g.sum() if g.sum() > 1e-6 else np.full(len(labels), 1.0 / len(labels), np.float32)

    if std < 0.06:  # still
        static = ("standing", "sitting", "lying")
        w = 0.65 if calibrated else 0.3
        if float(p_model[idx["sitting"]] + p_model[idx["lying"]]) < 1e-4:
            w = 1.0  # a model trained with all still postures merged into "standing" has no say in posture
        mix = w * group(static, p_heur) + (1 - w) * group(static, p_model)
        for lbl, v in zip(static, mix):
            out[idx[lbl]] += v
    elif float(p_heur[idx["running"]]) >= 0.8 or float(p_heur[idx["jumping"]]) >= 0.5:
        out[idx["running"]] += float(p_heur[idx["running"]])
        out[idx["jumping"]] += float(p_heur[idx["jumping"]])
    elif 1.2 <= f <= 2.6 and std > 0.08:  # stepping
        g = group(MOVING_GAIT, p_model)
        stairs = int(np.argmax(g[1:])) + 1
        if g[stairs] >= STAIRS_MIN_P:
            out[idx[MOVING_GAIT[stairs]]] += float(g[stairs])
            out[idx["walking"]] += 1 - float(g[stairs])
        else:
            out[idx["walking"]] += 0.9
    else:  # transitions and fidgeting: the old blend
        out = 0.85 * p_model + 0.15 * p_heur
    out[idx["fall"]] = max(out[idx["fall"]], fall)
    return out / out.sum()


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


class OnnxHAR:
    name = "onnx"

    def __init__(self, path: Path, device: str = "auto") -> None:
        from .runtime import create_session
        meta_path = path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.labels = self.meta.get("labels", LABELS)
        # trained with standing/sitting/lying as one "still" class (reported as standing): posture comes from
        # the wearer's gravity calibration instead (see WearableAnalyzer)
        self.static_merged = bool(self.meta.get("static_merged", False))
        if self.meta.get("window", WINDOW) != WINDOW or self.meta.get("channels", CHANNELS) != CHANNELS:
            raise ValueError(f"{path.name}: window/channels do not match this server version")
        self.session = create_session(path, device)
        self.input = self.session.get_inputs()[0].name
        # map model label order onto the canonical LABELS order
        self.index = [self.labels.index(lbl) if lbl in self.labels else -1 for lbl in LABELS]

    def predict(self, x: np.ndarray) -> np.ndarray:
        logits = self.session.run(None, {self.input: x[None].astype(np.float32)})[0][0]
        e = np.exp(logits - logits.max())
        p_model = e / e.sum()
        p = np.array([p_model[i] if i >= 0 else 0.0 for i in self.index], np.float32)
        return p / max(p.sum(), 1e-9)


_shared: dict[str, object] = {}


def load_har_backend(models_dir: Path, device: str = "auto"):
    """Shared learned model if one is trained, otherwise None (each device gets its own heuristic)."""
    if "onnx" not in _shared:
        path = models_dir / "har" / "har_tcn.onnx"
        model = None
        if path.exists():
            try:
                model = OnnxHAR(path, device)
            except Exception:
                log.exception("could not load HAR model %s, using heuristic HAR", path)
        else:
            log.info("No trained HAR model at %s: using heuristic activity recognition", path)
        _shared["onnx"] = model
    return _shared["onnx"]


def reset_har_backend() -> None:
    _shared.clear()


class ActivityTracker:
    """EMA over window probabilities + hysteresis on the displayed label."""

    def __init__(self, alpha: float = 0.5, switch_p: float = 0.5, switch_n: int = 2) -> None:
        self.alpha, self.switch_p, self.switch_n = alpha, switch_p, switch_n
        self.p = np.full(len(LABELS), 1.0 / len(LABELS), np.float32)
        self.label = "standing"
        self.candidate: str | None = None
        self.count = 0

    def update(self, p: np.ndarray) -> tuple[str, float]:
        self.p = self.alpha * p + (1 - self.alpha) * self.p
        top = LABELS[int(np.argmax(self.p))]
        if top == "fall":  # falls are handled by the dedicated detector, not the smoothed label
            order = np.argsort(self.p)[::-1]
            top = LABELS[int(order[1])]
        if top == self.label:
            self.candidate, self.count = None, 0
        elif float(self.p[LABELS.index(top)]) >= self.switch_p:
            self.count = self.count + 1 if self.candidate == top else 1
            self.candidate = top
            if self.count >= self.switch_n:
                self.label, self.candidate, self.count = top, None, 0
        return self.label, float(self.p[LABELS.index(self.label)])

    def probs(self) -> dict[str, float]:
        return {lbl: round(float(v), 3) for lbl, v in zip(LABELS, self.p)}

    @property
    def moving(self) -> bool:
        return self.label not in STATIC
