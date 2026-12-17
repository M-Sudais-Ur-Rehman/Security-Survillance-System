"""Rule-based action recognition from pose keypoints + track motion.

Actions: standing, walking, running, sitting, lying, falling, hands_up, punching/kicking (fast limb).
Good enough for a demo; day-6 stretch goal is a small classifier on keypoint sequences
(see docs/ARCHITECTURE.md section 5.3).
"""
import math
import time
from collections import defaultdict, deque

import numpy as np

from .types import (L_ANKLE, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, NOSE, R_ANKLE, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
                    Detection)

HISTORY_SECONDS = 3.0


def _pt(kp, i, min_vis=0.4):
    return kp[i, :2] if kp is not None and kp[i, 2] >= min_vis else None


def _mid(a, b):
    return (a + b) / 2 if a is not None and b is not None else (a if a is not None else b)


PUNCH_WRIST_SPEED = 3.0  # body-heights/s
PUNCH_REACH = 0.6        # a punch ends with the fist at least this many torso lengths from the neck
POSTURES = frozenset({"standing", "sitting", "lying"})


def _angle(a, b) -> float:
    """Angle in degrees between vectors a and b."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


def _from_vertical(v) -> float:
    """0 = vertical in the image, 90 = horizontal."""
    return abs(math.degrees(math.atan2(abs(float(v[0])), abs(float(v[1])) + 1e-6)))


def full_body(kp) -> bool:
    """Hips and at least one knee visible: enough of the body to judge posture (lying, sitting, falling).
    Close-up phone video often shows only head and shoulders; from that, every model and rule guesses
    "lying" or "falling" (2026-12-17 live test: 43 of 81 events were such guesses)."""
    if kp is None:
        return False
    hips = _pt(kp, L_HIP) is not None or _pt(kp, R_HIP) is not None
    knees = _pt(kp, L_KNEE) is not None or _pt(kp, R_KNEE) is not None
    return hips and knees


def leg_geometry(kp) -> list[tuple[float, float, float | None]]:
    """Per visible leg: (thigh angle from vertical, thigh length in px, knee angle or None).
    Knee angle 180 = straight leg, 90 = bent at a right angle (sitting on a chair)."""
    out = []
    for hi, ki, ai in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
        hip, knee, ank = _pt(kp, hi), _pt(kp, ki), _pt(kp, ai)
        if hip is None or knee is None:
            continue
        thigh = knee - hip
        knee_ang = _angle(hip - knee, ank - knee) if ank is not None else None
        out.append((_from_vertical(thigh), float(np.linalg.norm(thigh)), knee_ang))
    return out


class ActionRecognizer:
    def __init__(self) -> None:
        # track_id -> deque[(t, cx, cy, box_h, hip_y, wrists, box_bottom, neck, torso_len, ankle_sep)]
        self.history: dict[int, deque] = defaultdict(lambda: deque(maxlen=64))
        self.posture_sure: dict[int, bool] = {}  # track_id -> the last posture came from clear leg/torso geometry

    def speed(self, tid: int, window: float = 1.0) -> float:
        """Centre speed in body-heights per second (scale-invariant)."""
        h = self.history[tid]
        if len(h) < 2:
            return 0.0
        now = h[-1][0]
        old = next((s for s in h if now - s[0] <= window), h[0])
        dt = now - old[0]
        if dt <= 0:
            return 0.0
        dist = math.hypot(h[-1][1] - old[1], h[-1][2] - old[2])
        across = dist / max(h[-1][3], 1.0) / dt
        # walking towards or away from the camera barely moves the box centre, but the box grows or shrinks
        depth = abs(math.log(max(h[-1][3], 1.0) / max(old[3], 1.0))) / dt
        return max(across, depth * 0.8)

    def stepping(self, tid: int, window: float = 1.5) -> bool:
        """Legs alternating (left and right ankle swap places), the sign of walking even when the person
        stays in the same spot of the picture (walking towards the camera, on the spot, a treadmill)."""
        h = self.history[tid]
        if not h:
            return False
        now = h[-1][0]
        seps = [s[9] for s in h if now - s[0] <= window and s[9] is not None]
        if len(seps) < 4:
            return False
        for axis in (0, 1):
            v = [x[axis] for x in seps]
            if max(v) - min(v) < 0.08:
                continue
            centre = (max(v) + min(v)) / 2
            signs = [x > centre for x in v]
            if sum(1 for a, b in zip(signs, signs[1:]) if a != b) >= 2:
                return True
        return False

    def wrist_speed(self, tid: int, back: int = 0) -> float:
        """Fastest wrist speed relative to the body centre (body-heights/s) between samples -2-back and -1-back.

        Whole-body motion is subtracted so a person walking or a camera panning does not look like a punch."""
        h = self.history[tid]
        if len(h) < 2 + back:
            return 0.0
        cur, prev = h[-1 - back], h[-2 - back]
        if cur[5] is None or prev[5] is None:
            return 0.0
        dt = max(cur[0] - prev[0], 1e-3)
        body = np.array([cur[1] - prev[1], cur[2] - prev[2]])
        d = float(np.max(np.linalg.norm((cur[5] - prev[5]) - body, axis=1)))
        return d / max(cur[3], 1.0) / dt

    def punching(self, tid: int) -> bool:
        """Fast wrist motion in two consecutive intervals with a fist raised above the hips.

        One-frame keypoint jitter (small or blurred people) does not count, and neither does arm swing while
        walking: seen from a high CCTV angle people are foreshortened, so a normal swing moves the wrist several
        body-heights/s, but the hands stay at or below the hips."""
        if not (self.wrist_speed(tid) > PUNCH_WRIST_SPEED and self.wrist_speed(tid, 1) > PUNCH_WRIST_SPEED * 0.6):
            return False
        cur = self.history[tid][-1]
        hip_y, wrists = cur[4], cur[5]
        if hip_y is None or wrists is None:
            return True
        if not np.min(wrists[:, 1]) < hip_y - 0.05 * cur[3]:
            return False
        return self.arm_extended(tid)

    def arm_extended(self, tid: int) -> bool:
        """A punch throws the fist away from the body. A hand brought quickly to the neck, face or chest
        (holding the neck in pain, scratching, answering a phone) is just as fast but ends close to the neck.
        True when a wrist was at least PUNCH_REACH torso lengths from the neck in one of the last two samples,
        or when the neck/torso are not visible (no evidence either way)."""
        h = self.history[tid]
        seen = False
        for s in list(h)[-2:]:
            wrists, neck, torso = s[5], s[7], s[8]
            if wrists is None or neck is None or not torso:
                continue
            seen = True
            if float(np.max(np.linalg.norm(wrists - neck, axis=1))) >= PUNCH_REACH * torso:
                return True
        return not seen

    def __call__(self, dets: list[Detection], now: float | None = None) -> None:
        now = now or time.time()
        for d in dets:
            kp = d.keypoints
            hip = _mid(_pt(kp, L_HIP), _pt(kp, R_HIP))
            wrists = None
            lw, rw = _pt(kp, L_WRIST), _pt(kp, R_WRIST)
            if lw is not None and rw is not None:
                wrists = np.stack([lw, rw])
            ls, rs = _pt(kp, L_SHOULDER), _pt(kp, R_SHOULDER)
            neck = (ls + rs) / 2 if ls is not None and rs is not None else None
            torso = float(np.linalg.norm(neck - hip)) if neck is not None and hip is not None else None
            la, ra = _pt(kp, L_ANKLE), _pt(kp, R_ANKLE)
            sep = None if la is None or ra is None else ((la - ra) / max(d.height, 1.0)).tolist()
            cx, cy = d.center
            self.history[d.track_id].append((now, cx, cy, d.height, None if hip is None else float(hip[1]), wrists,
                                             float(d.bbox[3]), neck, torso, sep))
            d.action = self.classify(d)
        # forget old tracks
        for tid in [t for t, h in self.history.items() if now - h[-1][0] > HISTORY_SECONDS * 3]:
            del self.history[tid]
            self.posture_sure.pop(tid, None)

    def classify(self, d: Detection) -> str:
        kp = d.keypoints
        x1, y1, x2, y2 = d.bbox
        w, h = x2 - x1, y2 - y1
        sh = _mid(_pt(kp, L_SHOULDER), _pt(kp, R_SHOULDER))
        hip = _mid(_pt(kp, L_HIP), _pt(kp, R_HIP))
        ank = _mid(_pt(kp, L_ANKLE), _pt(kp, R_ANKLE))
        nose = _pt(kp, NOSE)
        lw, rw = _pt(kp, L_WRIST), _pt(kp, R_WRIST)

        # Torso angle from vertical (0 = upright, 90 = horizontal)
        torso_angle = None
        if sh is not None and hip is not None:
            v = sh - hip
            torso_angle = abs(math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-6)))

        hist = self.history[d.track_id]
        self.posture_sure[d.track_id] = False
        if not full_body(kp):
            # upper body only: no posture can be judged. Arm actions still can.
            if nose is not None and lw is not None and rw is not None and lw[1] < nose[1] and rw[1] < nose[1]:
                return "hands_up"
            if self.punching(d.track_id):
                return "punching"
            return "unknown"
        # Falling: hip dropped by > 0.4 body heights within ~1s and body now wide/horizontal
        # The drop is measured relative to the bottom of the box (the feet): someone walking towards a high
        # CCTV camera moves down the image as a whole, which is not a fall; in a fall the hips sink to the
        # floor while the feet stay put. Normalised by the tallest (upright) box height in the window.
        hips = [(s[0], s[6] - s[4], s[3]) for s in hist if s[4] is not None]
        if len(hips) >= 3 and hips[-1][0] - hips[0][0] > 0.3:
            recent = [(above, bh) for t, above, bh in hips if hips[-1][0] - t <= 1.0]
            legs_seen = any(_pt(kp, j) is not None for j in (13, 14, 15, 16))
            # sitting down also drops the hips fast, but the torso stays upright: a fall tilts the body
            tilted = torso_angle > 45 if torso_angle is not None else (w > h and legs_seen)
            if recent and tilted:
                tallest = max(bh for _, bh in recent)
                if (max(a for a, _ in recent) - recent[-1][0]) / max(tallest, 1) > 0.25:
                    return "falling"
        # Lying: the torso is clearly tilted. A wide box alone is weak evidence (a seated person with legs
        # stretched out, or someone cut off by a desk, also gives a wide box), so it counts only when the torso
        # is not visible or is itself leaning.
        legs = any(_pt(kp, j) is not None for j in (13, 14, 15, 16))
        body_axis = _from_vertical(ank - sh) if sh is not None and ank is not None else None
        self.posture_sure[d.track_id] = False
        if torso_angle is not None and torso_angle > 60 and (body_axis is None or body_axis > 50):
            self.posture_sure[d.track_id] = True
            return "lying"
        if w > h * 1.2 and hip is not None and legs and (torso_angle is None or torso_angle > 45):
            return "lying"
        if nose is not None and lw is not None and rw is not None and lw[1] < nose[1] and rw[1] < nose[1]:
            return "hands_up"
        if self.punching(d.track_id):
            return "punching"
        spd = self.speed(d.track_id)
        sitting, sure = self._sitting(kp, sh, hip, ank, torso_angle)
        if sitting and spd <= 0.5:  # people do not travel across the room while seated
            self.posture_sure[d.track_id] = sure
            return "sitting"
        if spd > 1.2:
            return "running"
        if spd > 0.25 or self.stepping(d.track_id):
            return "walking"
        self.posture_sure[d.track_id] = sure
        return "standing"

    @staticmethod
    def _sitting(kp, sh, hip, ank, torso_angle) -> tuple[bool, bool]:
        """(is sitting, the evidence is clear). Uses the bend of both legs, not one: a walking stride bends one
        knee a lot for a moment, but a seated person has both thighs raised or both knees bent.
        Seen from the front, a seated person's thighs point at the camera and look very short."""
        if torso_angle is not None and torso_angle > 50:
            return False, False
        torso = float(np.linalg.norm(sh - hip)) if sh is not None and hip is not None else 0.0
        legs = leg_geometry(kp)
        if legs and torso > 0:
            thigh_ang = sum(g[0] for g in legs) / len(legs)
            knees = [g[2] for g in legs if g[2] is not None]
            knee = sum(knees) / len(knees) if knees else None
            short = all(g[1] / torso < 0.45 for g in legs)
            if thigh_ang > 50 or (knee is not None and knee < 125 and len(knees) == len(legs)) or short:
                return True, len(legs) == 2
            if thigh_ang < 30 and (knee is None or knee > 150):
                return False, len(legs) == 2 and knee is not None
        # fallback: legs fold under the hips (vertical hip-to-ankle gap short compared with the torso)
        if hip is not None and ank is not None and torso > 0:
            return abs(ank[1] - hip[1]) / torso < 0.75, False
        return False, False
