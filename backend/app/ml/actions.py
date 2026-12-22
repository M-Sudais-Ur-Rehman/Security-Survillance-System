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


JUMP_RISE = 0.10         # feet leave the ground by this share of the body height, then come back down
KICK_ANKLE_SPEED = 2.5   # body-heights/s of the raised foot
MOVE_HOLD_S = 0.8        # a jump or kick stays shown this long (it lasts only a few frames)
PUNCH_WRIST_SPEED = 3.0  # body-heights/s
PUNCH_REACH = 0.6        # a punch ends with the fist at least this many torso lengths from the neck
POSTURES = frozenset({"standing", "sitting", "lying", "kneeling"})
MIN_PERSON_FRAC = 0.08   # a "person" box shorter than this share of the picture can't be judged (ceiling fan, far away)
RUN_SPEED = 1.2          # body-heights/s of the hips across the picture
SEATED_HIDDEN_HIP = 0.45  # legs hidden (sofa, desk): box ends within this many torso lengths below the hips
PHONE_ABOVE_NECK = 0.25   # a wrist this many torso lengths above the shoulder line, beside the head = phone at the ear
FRONTAL_SEAT_DROP = 0.56  # knee less than this many torso lengths below the hip (both legs) = seated facing us
FLOOR_HIP = 0.25         # hips within this share of the box height above its bottom = sitting on the floor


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


def too_small(d: Detection, frame_size: tuple[int, int] | None) -> bool:
    """Box too small (or too square and small) to be a person whose posture can be judged.
    2026-12-22 phone test: a ceiling fan (40x40 px boxes at the top of a 720p picture) was detected as a person,
    got person numbers and was shown "lying", raising fall alerts."""
    if d.source != "body" or frame_size is None:
        return False
    return d.height < MIN_PERSON_FRAC * frame_size[1]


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
        # track_id -> deque[(t, cx, cy, box_h, hip_y, wrists, box_bottom, neck, torso_len, ankle_sep, hip_xy)]
        self.history: dict[int, deque] = defaultdict(lambda: deque(maxlen=64))
        self.last: dict[int, str] = {}  # track_id -> last action decided from a sharp frame
        self.frame_size: tuple[int, int] | None = None  # (w, h), set by the pipeline each frame
        self.posture_sure: dict[int, bool] = {}  # track_id -> the last posture came from clear leg/torso geometry
        self.torso_tilt: dict[int, float | None] = {}  # track_id -> last torso angle from vertical (None = unseen)
        self.move_until: dict[int, tuple[str, float]] = {}  # track -> (jumping/kicking, shown until)

    def speed(self, tid: int, window: float = 1.0) -> float:
        """Body speed in body-heights per second (scale-invariant): the larger of the two parts below."""
        across, depth = self.speed_parts(tid, window)
        return max(across, depth * 0.8)

    def speed_parts(self, tid: int, window: float = 1.0) -> tuple[float, float]:
        """(across the picture, towards/away from the camera), both in body-heights per second.

        Across follows the hips when both samples show them: arms waving or legs crossing move the box centre
        but not the hips (2026-12-17: a person sitting on the floor and gesturing was called "walking").
        Towards/away follows the torso length when both samples show it, else the box height: someone walking
        towards the camera barely moves across the picture, but grows."""
        h = self.history[tid]
        if len(h) < 2:
            return 0.0, 0.0
        now = h[-1][0]
        old = next((s for s in h if now - s[0] <= window), h[0])
        cur = h[-1]
        dt = cur[0] - old[0]
        if dt <= 0:
            return 0.0, 0.0
        if cur[10] is not None and old[10] is not None:
            dist = math.hypot(cur[10][0] - old[10][0], cur[10][1] - old[10][1])
        else:
            dist = math.hypot(cur[1] - old[1], cur[2] - old[2])
        across = dist / max(cur[3], 1.0) / dt
        if cur[8] and old[8]:
            depth = abs(math.log(max(cur[8], 1.0) / max(old[8], 1.0))) / dt
        else:
            depth = abs(math.log(max(cur[3], 1.0) / max(old[3], 1.0))) / dt
        return across, depth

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
            if d.blurred:
                # motion-blurred crop: its keypoints are guesses. Keep the last sharp decision and leave the
                # history alone, so a blurred frame can never start a fall or a run by itself.
                d.action = self.last.get(d.track_id, "unknown")
                continue
            self.history[d.track_id].append((now, cx, cy, d.height, None if hip is None else float(hip[1]), wrists,
                                             float(d.bbox[3]), neck, torso, sep,
                                             None if hip is None else (float(hip[0]), float(hip[1])),
                                             None if la is None or ra is None else np.stack([la, ra])))
            d.action = self.classify(d)
            self.last[d.track_id] = d.action
        # forget old tracks
        for tid in [t for t, h in self.history.items() if now - h[-1][0] > HISTORY_SECONDS * 3]:
            del self.history[tid]
            self.posture_sure.pop(tid, None)
            self.torso_tilt.pop(tid, None)
            self.last.pop(tid, None)
            self.move_until.pop(tid, None)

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
        self.torso_tilt[d.track_id] = torso_angle
        if too_small(d, self.frame_size):
            return "unknown"
        if not full_body(kp):
            # upper body only: standing, lying or falling can't be judged. Arm actions still can, and so can
            # sitting behind a sofa or desk (2026-12-22: 81% "unknown" with two people sitting close to the phone).
            if nose is not None and lw is not None and rw is not None and lw[1] < nose[1] and rw[1] < nose[1]:
                return "hands_up"
            if self.punching(d.track_id):
                return "punching"
            if self.on_phone(d.track_id):
                return "using_phone"
            if self._seated_hidden_legs(d, kp, sh, hip, torso_angle):
                return "sitting"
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
        move = self._quick_move(d.track_id, kp, torso_angle)
        if move:
            return move
        if self.on_phone(d.track_id):
            return "using_phone"
        cut = self.frame_size is not None and d.bbox[3] >= self.frame_size[1] * 0.95
        if not cut and sh is not None and hip is not None:
            torso_len = float(np.linalg.norm(sh - hip))
            pose = self._crouch_or_bend(kp, hip, ank, torso_len, torso_angle, body_axis)
            if pose:
                return pose
        across, depth = self.speed_parts(d.track_id)
        spd = max(across, depth * 0.8)
        # a box cut off by the bottom edge of the picture says nothing about where the floor is
        if not cut and self._kneeling(kp, d.bbox, torso_angle):
            self.posture_sure[d.track_id] = True
            return "kneeling"
        floor = not cut and self._on_floor(hip, d.bbox, torso_angle)
        sitting, sure = self._sitting(kp, sh, hip, ank, torso_angle)
        if not sitting and torso_angle is not None and torso_angle < 35 and spd <= 0.2 \
                and not self.stepping(d.track_id) and sh is not None and hip is not None:
            sitting = self._frontal_seat(kp, float(np.linalg.norm(sh - hip)))
        if floor or (sitting and spd <= 0.5):  # people do not travel across the room while seated
            self.posture_sure[d.track_id] = sure or floor
            return "sitting"
        stepping = self.stepping(d.track_id)
        # running needs the hips to cross the picture fast, or the body to grow/shrink fast while the legs
        # alternate. A close or handheld shot changes size quickly without anyone running.
        if across > RUN_SPEED or (depth * 0.8 > RUN_SPEED and stepping):
            return "running"
        if spd > 0.25 or stepping:
            return "walking"
        self.posture_sure[d.track_id] = sure
        return "standing"

    def _quick_move(self, tid: int, kp, torso_angle) -> str | None:
        """Jumping and kicking, from the last second of the track. Both last only a few frames, so once seen the
        label is held for MOVE_HOLD_S.

        jumping: the feet (box bottom) rise clearly above the ground level of the moments before and after, with
                 the hips rising too and the body upright. Walking towards or away from the camera moves the feet
                 one way only, so it doesn't count.
        kicking: one ankle swung up fast to above the other leg's knee while that foot stays down."""
        now = self.history[tid][-1][0]
        held = self.move_until.get(tid)
        if held and now <= held[1]:
            return held[0]
        h = [x for x in self.history[tid] if now - x[0] <= 1.2]
        if len(h) >= 5 and (torso_angle is None or torso_angle < 30):
            bh = float(np.median([x[3] for x in h]))
            bottoms = [x[6] for x in h]
            k = int(np.argmin(bottoms))
            if 0 < k < len(h) - 1:
                before, after, peak = max(bottoms[:k]), max(bottoms[k + 1:]), bottoms[k]
                hip_k, hip_b = h[k][4], [x[4] for x in h[:k] if x[4] is not None]
                if (before - peak > JUMP_RISE * bh and after - peak > JUMP_RISE * bh and abs(before - after) < 0.06 * bh
                        and hip_k is not None and hip_b and max(hip_b) - hip_k > 0.7 * JUMP_RISE * bh
                        and max(x[3] for x in h) / max(min(x[3] for x in h), 1.0) < 1.25):
                    self.move_until[tid] = ("jumping", now + MOVE_HOLD_S)
                    return "jumping"
        cur, prev = self.history[tid][-1], (self.history[tid][-2] if len(self.history[tid]) > 1 else None)
        lk, rk = _pt(kp, L_KNEE), _pt(kp, R_KNEE)
        if prev is not None and cur[11] is not None and prev[11] is not None and lk is not None and rk is not None and cur[8]:
            dt = max(cur[0] - prev[0], 1e-3)
            for i, other_knee in ((0, rk), (1, lk)):
                up = cur[11][i][1] < other_knee[1] - 0.1 * cur[8]          # foot above the other knee
                planted = cur[11][1 - i][1] > other_knee[1] + 0.3 * cur[8]  # the other foot still down
                fast = float(np.linalg.norm(cur[11][i] - prev[11][i])) / max(cur[3], 1.0) / dt > KICK_ANKLE_SPEED
                if up and planted and fast:
                    self.move_until[tid] = ("kicking", now + MOVE_HOLD_S)
                    return "kicking"
        return None

    @staticmethod
    def _crouch_or_bend(kp, hip, ank, torso: float, torso_angle, body_axis) -> str | None:
        """squatting: upright-ish torso, feet only a little below the hips (legs folded), knees not far below the
        hips. Sitting on the floor has the feet level with the hips; on a chair the lower legs keep the feet a full
        shin length down.
        picking_up: bent forward at the hips (torso 45-80 degrees) on straight legs, feet well below the hips."""
        if ank is None or torso <= 0 or torso_angle is None:
            return None
        lk, rk = _pt(kp, L_KNEE), _pt(kp, R_KNEE)
        drop = (ank[1] - hip[1]) / torso
        if torso_angle < 50 and lk is not None and rk is not None and 0.3 <= drop < 0.75 \
                and max(lk[1], rk[1]) < hip[1] + 0.3 * torso:
            return "squatting"
        if 45 <= torso_angle <= 80 and drop > 1.0 and (body_axis is None or body_axis < 40):
            return "picking_up"
        return None

    def on_phone(self, tid: int, window: float = 1.0) -> bool:
        """Phone held to the ear: one wrist clearly above the shoulder line and beside the head, the other low,
        for most of the last second. Holding the neck keeps the wrist at shoulder level, so it doesn't count."""
        h = self.history[tid]
        if not h:
            return False
        now = h[-1][0]
        recent = [s for s in h if now - s[0] <= window]
        if len(recent) < 4 or now - recent[0][0] < 0.6 * window:
            return False
        hits = 0
        for s in recent:
            wrists, neck, torso = s[5], s[7], s[8]
            if wrists is None or neck is None or not torso:
                continue
            up = [(neck[1] - w[1]) / torso >= PHONE_ABOVE_NECK and abs(w[0] - neck[0]) / torso <= 0.6 for w in wrists]
            low = [(w[1] - neck[1]) / torso >= 0.2 for w in wrists]
            if (up[0] and low[1]) or (up[1] and low[0]):
                hits += 1
        return hits >= 0.7 * len(recent)

    def _seated_hidden_legs(self, d: Detection, kp, sh, hip, torso_angle) -> bool:
        """Sitting with the legs hidden by a sofa or desk: the hips show, the knees don't, the torso is upright
        and still, and the box ends just below the hips, though not at the picture's bottom edge (there the legs
        are simply out of view). Someone standing behind a counter looks the same, which is why the hips must
        also have been still for a second.

        2026-12-22 replay: a person standing close to the phone, cut at mid-thigh with the box ending at 88-95% of
        the picture, a face filling the frame, and a thin box on a pile of jackets all passed the first version.
        So the box must end well above the bottom edge, be a mid-sized person, and have normal shoulders."""
        from ..config import settings
        if not settings.upper_body_sitting or self.frame_size is None:
            return False
        if hip is None or sh is None or torso_angle is None or torso_angle > 25:
            return False
        fh = self.frame_size[1]
        if d.bbox[3] > fh * 0.92 or not (0.2 * fh <= d.height <= 0.55 * fh):
            return False
        torso = float(np.linalg.norm(sh - hip))
        if torso <= 0 or (d.bbox[3] - hip[1]) / torso > SEATED_HIDDEN_HIP:
            return False
        ls, rs = _pt(kp, L_SHOULDER), _pt(kp, R_SHOULDER)
        if ls is None or rs is None or not (0.35 <= abs(ls[0] - rs[0]) / torso <= 1.3):
            return False
        if _pt(kp, NOSE) is None or (d.bbox[2] - d.bbox[0]) < 0.25 * d.height:
            return False
        h = self.history[d.track_id]
        if len(h) < 4 or h[-1][0] - h[0][0] < 1.0:
            return False
        across, depth = self.speed_parts(d.track_id)
        return across <= 0.15 and depth <= 0.3

    @staticmethod
    def _frontal_seat(kp, torso: float) -> bool:
        """Seated, facing the camera: the thighs point at the lens, so in the picture each knee sits only a little
        below its hip. Standing, the knee is about 0.8 torso lengths below the hip.
        Measured on 2026-12-22 phone tests (knee drop / torso): upright on a chair 0.31-0.53, slouched 0.61; standing
        or walking 0.59-0.79 (phone at chest height foreshortens standing legs too). So the cut is 0.56, both legs
        must agree, and the caller also requires the hips to be still (walking frames move)."""
        drops = []
        for hi, ki in ((L_HIP, L_KNEE), (R_HIP, R_KNEE)):
            hip, knee = _pt(kp, hi), _pt(kp, ki)
            if hip is None or knee is None:
                return False
            drops.append((knee[1] - hip[1]) / torso)
        return max(drops) < FRONTAL_SEAT_DROP

    @staticmethod
    def _on_floor(hip, bbox, torso_angle) -> bool:
        """Sitting on the floor: upright torso with the hips almost at the bottom of the box. A standing person's
        hips are about half-way up, and someone sitting on a chair still has their lower legs below the hips."""
        if hip is None or torso_angle is None or torso_angle > 40:
            return False
        h = bbox[3] - bbox[1]
        return h > 0 and (bbox[3] - hip[1]) / h < FLOOR_HIP

    @staticmethod
    def _kneeling(kp, bbox, torso_angle) -> bool:
        """Upright torso and thighs with the knees on the floor: the knees are at the bottom of the box and the
        shins (if seen at all) lie flat behind them, so the ankles are about as high as the knees."""
        if torso_angle is None or torso_angle > 35:
            return False
        h = bbox[3] - bbox[1]
        if h <= 0:
            return False
        knees = [k for k in (_pt(kp, L_KNEE), _pt(kp, R_KNEE)) if k is not None]
        legs = leg_geometry(kp)
        if not knees or not legs or max(g[0] for g in legs) > 35:
            return False
        if any((bbox[3] - k[1]) / h > 0.12 for k in knees):
            return False
        thigh = max(g[1] for g in legs)
        seen = False
        for ai, k in ((L_ANKLE, _pt(kp, L_KNEE)), (R_ANKLE, _pt(kp, R_KNEE))):
            a = _pt(kp, ai)
            if a is None or k is None:
                continue
            seen = True
            if a[1] - k[1] > 0.5 * thigh:
                return False  # this ankle hangs well below its knee: the leg is standing on it
        # Without a visible ankle there is no telling a kneeling person from a standing one whose feet are
        # hidden (desk, cut off a little above the picture's edge): 14% of a standing/walking phone test read
        # "kneeling" on 2026-12-22. Only call it when a shin is seen lying flat.
        return seen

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
