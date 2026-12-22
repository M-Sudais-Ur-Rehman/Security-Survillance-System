"""Live recognizers used by DevicePipeline.

LearnedActionRecognizer
  Keeps a WINDOW_SECONDS keypoint buffer per track. Each frame it runs the rules (fallback and source
  of the loitering/fall history), then, if a learned action model is active, classifies every track's
  window in one batch and smooths the probabilities over time so labels do not flicker.

LearnedInteractionDetector
  Rule-based "approach" detection stays. For every pair of people close enough to interact, the
  learned interaction model (if active) classifies the pair window: talking, handshake, hug, pushing,
  fighting or no_interaction. With no active model (v0) the old rules run unchanged.

Both attach the keypoint window to the events they raise, so an operator can confirm or correct the
label later and it becomes training data (see api/actions.py).
"""
from __future__ import annotations

import math
import time
from collections import defaultdict, deque

import numpy as np

from ...config import settings
from ..actions import POSTURES, ActionRecognizer, full_body, too_small
from ..interaction import InteractionDetector
from ..types import DetectedEvent, Detection
from .registry import get_registry
from .windows import WINDOW_SECONDS, make_window

SMOOTH = 0.5  # weight of the previous smoothed probabilities
PAIR_MAX_DIST = 2.0  # centre distance in mean body heights for a pair to be classified
MIN_INTERACTION_CONF = 0.55


class PseudoLabeler:
    """Optional: store very confident live predictions as low-weight training samples.

    Off unless ACTION_PSEUDO_LABEL_CONF > 0. Rate-limited per track, never used for holdout, and capped at
    half the number of human labels in training, so the model cannot drift on its own mistakes.
    """

    def __init__(self, task: str) -> None:
        self.task = task
        self.last: dict = {}

    def maybe(self, key, window: dict | None, label: str, conf: float, device_id: int | None) -> None:
        thr = settings.action_pseudo_label_conf
        if thr <= 0 or conf < thr or window is None or label == "no_interaction":
            return
        now = time.time()
        if now - self.last.get(key, 0.0) < 60:
            return
        self.last[key] = now
        from .dataset import add_sample

        add_sample(self.task, window, label, "pseudo", f"pseudo:{device_id}:{int(now // 600)}",
                   device_id=device_id, weight=0.3)


class LabelStabilizer:
    """Hysteresis for per-track labels: a new label must win `hold` consecutive frames before it is shown
    (URGENT labels such as falling switch at once). Stops one-frame flips like standing->sitting->standing,
    which otherwise become false events. Applies to both the rules and the learned model."""

    URGENT = frozenset({"falling"})

    def __init__(self, hold: int = 2) -> None:
        self.hold = hold
        self.state: dict = {}  # key -> [shown, candidate, candidate_count, frames_shown]

    def update(self, key, label: str) -> tuple[str, int]:
        st = self.state.get(key)
        if st is None:
            self.state[key] = [label, label, 0, 1]
            return label, 1
        shown, cand, n, age = st
        if label == shown:
            st[1:] = [shown, 0, age + 1]
            return shown, age + 1
        n = n + 1 if label == cand else 1
        if n >= (1 if label in self.URGENT else self.hold):
            st[:] = [label, label, 0, 1]
            return label, 1
        st[1:] = [label, n, age + 1]
        return shown, age + 1

    def forget(self, keys) -> None:
        for k in keys:
            self.state.pop(k, None)


class TrackBuffer:
    """Last WINDOW_SECONDS of (t, keypoints, bbox) per track id; builds single and pair windows."""

    def __init__(self) -> None:
        self.buf: dict[int, deque] = defaultdict(deque)

    def add(self, dets: list[Detection], now: float) -> None:
        for d in dets:
            if d.keypoints is None or d.blurred:  # blurred frames would teach the window guessed joints
                continue
            b = self.buf[d.track_id]
            b.append((now, np.asarray(d.keypoints, dtype=np.float32).copy(), np.asarray(d.bbox, dtype=np.float32)))
            while b and now - b[0][0] > WINDOW_SECONDS:
                b.popleft()

    def prune(self, now: float) -> list[int]:
        gone = [t for t, b in self.buf.items() if not b or now - b[-1][0] > 3 * WINDOW_SECONDS]
        for t in gone:
            self.buf.pop(t, None)
        return gone

    def __len__(self) -> int:
        return len(self.buf)

    def frames(self, tid: int) -> int:
        return len(self.buf.get(tid, ()))

    def window(self, tid: int, since: float | None = None) -> dict | None:
        b = [f for f in self.buf.get(tid, ()) if since is None or f[0] >= since]
        if not b:
            return None
        return make_window([(t, kp[None], bb[None]) for t, kp, bb in b])

    def pair_window(self, a: int, b: int, since: float | None = None) -> dict | None:
        fb = {f[0]: f for f in self.buf.get(b, ())}
        frames = [(t, np.stack([kp, fb[t][1]]), np.stack([bb, fb[t][2]]))
                  for t, kp, bb in self.buf.get(a, ()) if t in fb and (since is None or t >= since)]
        return make_window(frames) if len(frames) >= 2 else None


MODEL_SURE_DOWN = 0.8   # model probability of lying/falling that can overrule an upright-looking rule posture
MODEL_SURE_FRAMES = 25  # ... when held this many analysed frames in a row (~2.5 s; shorter runs were false on replays)


class LearnedActionRecognizer:
    def __init__(self, device_id: int | None = None) -> None:
        self.device_id = device_id
        self.rules = ActionRecognizer()
        self.tracks = TrackBuffer()
        self.smooth: dict[int, np.ndarray] = {}
        self.stable = LabelStabilizer(settings.action_hold_frames)
        self.sure_down: dict[int, int] = {}  # track -> consecutive frames the model was very sure of lying/falling
        self.version: int | None = None
        self.pseudo = PseudoLabeler("action")

    def __call__(self, dets: list[Detection], now: float | None = None) -> None:
        now = now or time.time()
        self.rules(dets, now)  # sets d.action from the rules; also the fallback
        self.tracks.add(dets, now)
        gone = self.tracks.prune(now)
        for tid in gone:
            self.smooth.pop(tid, None)
        self.stable.forget(gone)

        version, clf = get_registry("action").current()
        if version != self.version:
            self.smooth.clear()
            self.stable.state.clear()
            self.version = version
        if clf is not None:
            ready = [d for d in dets if self.tracks.frames(d.track_id) >= 2 and full_body(d.keypoints)
                     and not d.blurred and not too_small(d, self.rules.frame_size)]
            if ready:
                windows = [self.window(d.track_id) for d in ready]
                probs = clf.predict_proba(windows)
                for d, w, p in zip(ready, windows, probs):
                    prev = self.smooth.get(d.track_id)
                    s = p if prev is None or prev.shape != p.shape else SMOOTH * prev + (1 - SMOOTH) * p
                    self.smooth[d.track_id] = s
                    i = int(s.argmax())
                    rule = d.action
                    d.action, d.action_conf = clf.classes[i], float(s[i])
                    d.rule_action, d.model_action = rule, d.action
                    sure = d.action in ("lying", "falling") and d.action_conf >= MODEL_SURE_DOWN
                    self.sure_down[d.track_id] = self.sure_down.get(d.track_id, 0) + 1 if sure else 0
                    if self._geometry_wins(d.track_id, rule, d.action):
                        d.action = rule
                        d.action_conf = float(s[clf.classes.index(rule)]) if rule in clf.classes else None
                    else:
                        self.pseudo.maybe(d.track_id, w, d.action, d.action_conf, self.device_id)
        for d in dets:
            shown, d.action_stable = self.stable.update(d.track_id, d.action)
            if shown != d.action:  # held back by hysteresis: show the previous label (and its probability)
                d.action = shown
                s = self.smooth.get(d.track_id)
                if s is not None and clf is not None and shown in clf.classes:
                    d.action_conf = float(s[clf.classes.index(shown)])

    def _geometry_wins(self, tid: int, rule: str | None, learned: str) -> bool:
        """Where the pose geometry is unambiguous it overrides the learned model, which was trained mostly on
        eye-level lab footage (NTU) and mixes up postures from CCTV angles.

        * standing / sitting / lying: the rules measure torso tilt, thigh angle and knee bend directly. When both
          legs and the torso are clearly visible, the geometric posture is kept.
        * punching needs the fist to travel away from the body: a hand brought fast to the neck or face (holding
          the neck in pain, a phone call) was reported as a punch.
        * a lying label on someone who is walking across the frame is a model error."""
        if rule is None or rule == learned:
            return False
        if learned in ("lying", "falling") and self.sure_down.get(tid, 0) >= MODEL_SURE_FRAMES \
                and rule in ("standing", "walking", "hands_up", "sitting", "kneeling", "unknown") \
                and self.rules.speed_parts(tid)[0] < 0.4:
            # 2026-12-22 test: lying on the floor with the feet towards a low phone looks upright to the rules
            # (foreshortened torso, arms up read as hands_up), while the model said lying at 0.9+. A very sure
            # model held for a second, on someone not travelling across the picture, wins.
            return False
        if learned == "other":  # the model only knows "something harmless"; the rules say which posture
            return True
        if learned in POSTURES and rule in POSTURES:
            return self.rules.posture_sure.get(tid, False)
        if rule == "using_phone" and learned in POSTURES | {"walking"}:
            return True  # the model has no phone class; the rule sees the hand held at the ear
        if learned == "punching":
            return not self.rules.arm_extended(tid)
        if learned == "lying" and rule in ("walking", "running"):
            return True
        if learned in ("falling", "lying") and rule in ("standing", "walking", "running", "sitting", "kneeling") \
                and self.rules.posture_sure.get(tid, False):
            return True  # the geometry clearly sees an upright or seated body
        tilt = self.rules.torso_tilt.get(tid)
        if learned in ("falling", "lying") and rule not in ("falling", "lying") and tilt is not None and tilt < 35:
            # shoulders straight above the hips: nobody lies or falls like that. A real fall tilts the torso
            # within a few frames, and the rules' own fall check (hip drop + tilt) still fires.
            # 2026-12-22 replay of a standing/walking phone test: 4% "falling" shown without this.
            return True
        return False

    @property
    def model_version(self) -> int:
        return self.version or 0

    def window(self, tid: int, since: float | None = None) -> dict | None:
        return self.tracks.window(tid, since)

    def pair_window(self, a: int, b: int, since: float | None = None) -> dict | None:
        return self.tracks.pair_window(a, b, since)


class LearnedInteractionDetector:
    def __init__(self, actions: LearnedActionRecognizer, device_id: int | None = None) -> None:
        self.actions = actions
        self.device_id = device_id
        self.rules = InteractionDetector()
        self.smooth: dict[tuple[int, int], np.ndarray] = {}
        self.version: int | None = None
        self.pseudo = PseudoLabeler("interaction")

    def __call__(self, dets: list[Detection], now: float | None = None) -> list[DetectedEvent]:
        now = now or time.time()
        rule_events = self.rules(dets, now)
        version, clf = get_registry("interaction").current()
        if version != self.version:
            self.smooth.clear()
            self.version = version
        if clf is None:  # rules only, but keep the pair window so operators can label it
            for e in rule_events:
                tr = e.data.get("tracks")
                if tr and len(tr) == 2:
                    e.window, e.task = self.actions.pair_window(*tr), "interaction"
            return rule_events

        events = [e for e in rule_events if e.type == "approach"]
        pairs, windows = [], []
        for i, a in enumerate(dets):
            if not full_body(a.keypoints):
                continue
            for b in dets[i + 1:]:
                if not full_body(b.keypoints):
                    continue  # the pair model was trained on whole bodies; a head-and-shoulders pair is a guess
                scale = max((a.height + b.height) / 2, 1.0)
                if math.dist(a.center, b.center) / scale > PAIR_MAX_DIST:
                    continue
                key = tuple(sorted((a.track_id, b.track_id)))
                w = self.actions.pair_window(*key)
                if w is not None:
                    pairs.append(key)
                    windows.append(w)
        live = set(pairs)
        for k in [k for k in self.smooth if k not in live]:
            self.smooth.pop(k)
        if not windows:
            return events
        probs = clf.predict_proba(windows)
        for key, w, p in zip(pairs, windows, probs):
            prev = self.smooth.get(key)
            s = p if prev is None or prev.shape != p.shape else SMOOTH * prev + (1 - SMOOTH) * p
            self.smooth[key] = s
            i = int(s.argmax())
            label, conf = clf.classes[i], float(s[i])
            self.pseudo.maybe(key, w, label, conf, self.device_id)
            if label != "no_interaction" and conf >= MIN_INTERACTION_CONF:
                ev = DetectedEvent("interaction", label, conf, key[0], data={"tracks": list(key)})
                ev.window, ev.task = w, "interaction"
                events.append(ev)
        return events
