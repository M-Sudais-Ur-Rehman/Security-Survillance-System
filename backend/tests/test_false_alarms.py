"""Regression tests for false alarms found in the integration end-to-end run (2026-12-03)."""
import numpy as np
import pytest

from app.ml.actions import ActionRecognizer
from app.ml.imu import WearableAnalyzer
from app.ml.interaction import InteractionDetector
from app.ml.types import Detection
from app.sim.imu_synth import ImuSynth


def person(tid, x, y=300.0, h=200.0, action=None):
    d = Detection(tid, (x - h / 4, y - h / 2, x + h / 4, y + h / 2), 0.9, None)
    d.action = action
    return d


def run(frames, fps=10.0):
    det = InteractionDetector()
    out = []
    for i, dets in enumerate(frames):
        out += det(dets, 1000.0 + i / fps)
    return [e.type for e in out]


def test_passers_by_both_running_is_not_a_fight():
    # two people run past each other in opposite directions: close for only ~0.4 s
    frames = [[person(1, 100 + 30 * i, action="running"), person(2, 700 - 30 * i, action="running")] for i in range(20)]
    assert "fight" not in run(frames)


def test_running_side_by_side_is_not_a_fight():
    frames = [[person(1, 100 + 30 * i, action="running"), person(2, 160 + 30 * i, action="running")] for i in range(30)]
    assert "fight" not in run(frames)


def test_people_at_different_depths_are_not_interacting():
    # small (far) and big (near) box overlapping in the image only
    frames = [[person(1, 300, h=80, action="punching"), person(2, 320, h=240, action="standing")] for _ in range(30)]
    assert not {"fight", "interaction"} & set(run(frames))


def test_sustained_punching_is_a_fight():
    frames = [[person(1, 300, action="punching" if i % 5 else "standing"), person(2, 380, action="standing")]
              for i in range(20)]
    assert "fight" in run(frames)


def test_single_frame_punch_is_not_a_fight():
    frames = [[person(1, 300, action="punching" if i == 5 else "standing"), person(2, 380)] for i in range(20)]
    assert "fight" not in run(frames)


def _kp(cx, cy, h, wrist_dx=0.0):
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, 0], k[:, 1] = cx, cy
    k[5:7, 1] = k[11:13, 1] = cy  # shoulders / hips
    k[5, 1] = k[6, 1] = cy - h * 0.3
    k[15:17, 1] = cy + h * 0.45  # ankles
    k[9:11, 0] = cx + wrist_dx
    k[0, 1] = cy - h * 0.45
    return k


def test_wrist_jitter_and_walking_are_not_punching():
    rec = ActionRecognizer()
    labels = []
    for i in range(30):
        cx = 100 + 8 * i  # walking: whole body (incl. wrists) moves
        jitter = 25.0 if i == 12 else 0.0  # one-frame keypoint glitch
        d = Detection(1, (cx - 50, 200, cx + 50, 400), 0.9, _kp(cx, 300, 200, jitter))
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    assert "punching" not in labels


@pytest.mark.parametrize("seed", range(6))
def test_wearable_lying_after_fall_is_not_sitting(seed):
    s = ImuSynth(seed=seed)
    w = WearableAnalyzer()
    samples = s.generate("standing", 3) + s.generate("walking", 10) + s.generate("fall", 1) + s.generate("lying", 15)
    for i in range(0, len(samples), 12):
        w.add(samples[i:i + 12])
    assert w.snapshot().activity == "lying"


@pytest.mark.parametrize("seed", range(4))
def test_wearable_sitting_after_hard_sit_down(seed):
    s = ImuSynth(seed=seed)
    w = WearableAnalyzer()
    samples = s.generate("walking", 10) + s.generate("sit_down_hard", 1) + s.generate("sitting", 15)
    for i in range(0, len(samples), 12):
        w.add(samples[i:i + 12])
    assert w.snapshot().activity == "sitting"


def _body(cx, top, h, hip_frac=0.55, wrist_y=None, tilt=0.0):
    """Keypoints for a person whose box spans [top, top + h]; tilt shifts the shoulders sideways."""
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, 0] = cx
    hip = top + h * hip_frac
    k[0, 1] = top + 0.05 * h
    k[5:7, 1] = top + 0.2 * h
    k[5:7, 0] = cx + tilt
    k[11:13, 1] = hip
    k[13:15, 1] = top + 0.82 * h  # knee ~0.8 torso lengths below the hip, as measured on a real standing person
    k[15:17, 1] = top + h
    k[9:11, 1] = hip + 0.05 * h if wrist_y is None else wrist_y
    return k


def test_walking_towards_high_camera_is_not_a_fall():
    # High CCTV angle: a person walks towards the camera, sliding down the image quickly while the torso
    # looks tilted from perspective. Feet move down with the hips, so this is not a fall.
    rec = ActionRecognizer()
    labels = []
    for i in range(20):
        top, h = 100 + 25 * i, 120.0
        d = Detection(1, (190, top, 250, top + h), 0.9, _body(220, top, h, tilt=60.0))
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    assert "falling" not in labels


def test_real_fall_still_detected():
    # Feet stay on the floor (box bottom fixed) while the hips drop and the body tips over.
    rec = ActionRecognizer()
    labels = []
    bottom = 400.0
    for i in range(15):
        f = min(1.0, max(0.0, (i - 5) / 5))
        h = 200 - 140 * f
        tilt = 120 * f
        d = Detection(1, (150 - 60 * f, bottom - h, 250 + 60 * f, bottom), 0.9, _body(200, bottom - h, h, tilt=tilt))
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    assert "falling" in labels


def test_arm_swing_seen_from_above_is_not_punching():
    # Foreshortened (small) person swinging arms fast at hip level: fast wrists but hands never raised.
    rec = ActionRecognizer()
    labels = []
    for i in range(30):
        k = _body(200, 200, 80)
        k[9, 0], k[10, 0] = 200 + (30 if i % 2 else -30), 200 - (30 if i % 2 else -30)
        d = Detection(1, (180, 200, 220, 280), 0.9, k)
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    assert "punching" not in labels


def test_raised_fast_fists_are_punching():
    rec = ActionRecognizer()
    labels = []
    for i in range(30):
        k = _body(200, 100, 200, wrist_y=150.0)
        k[9, 0] = k[10, 0] = 200 + (90 if i % 2 else 0)
        d = Detection(1, (150, 100, 250, 300), 0.9, k)
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    assert "punching" in labels


# ---- 2026-12-17 live review: posture confusion and neck-holding reported as punching ----

def _seated(cx=200.0, top=100.0, torso=100.0, facing_camera=False):
    """Upright torso, thighs raised (side view) or foreshortened (facing the camera), shins down."""
    k = np.zeros((17, 3)); k[:, 2] = 0.9
    sh_y, hip_y = top + 0.3 * torso, top + 1.3 * torso
    k[0] = (cx, top, 0.9)
    k[5] = (cx - 20, sh_y, 0.9); k[6] = (cx + 20, sh_y, 0.9)
    k[7] = (cx - 25, sh_y + 50, 0.9); k[8] = (cx + 25, sh_y + 50, 0.9)
    k[9] = (cx - 20, hip_y - 10, 0.9); k[10] = (cx + 20, hip_y - 10, 0.9)
    k[11] = (cx - 12, hip_y, 0.9); k[12] = (cx + 12, hip_y, 0.9)
    if facing_camera:
        k[13] = (cx - 15, hip_y + 30, 0.9); k[14] = (cx + 15, hip_y + 30, 0.9)
    else:
        k[13] = (cx + 80, hip_y + 5, 0.9); k[14] = (cx + 85, hip_y + 5, 0.9)
    k[15] = (k[13, 0], k[13, 1] + 85, 0.9); k[16] = (k[14, 0], k[14, 1] + 85, 0.9)
    return k


def _box(k):
    return (k[:, 0].min() - 10, k[:, 1].min() - 10, k[:, 0].max() + 10, k[:, 1].max() + 10)


@pytest.mark.parametrize("facing", [False, True])
def test_seated_person_is_sitting_not_standing_or_lying(facing):
    rec = ActionRecognizer()
    labels = []
    for i in range(20):
        k = _seated(facing_camera=facing)
        d = Detection(1, _box(k), 0.9, k)
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    assert labels[-1] == "sitting", labels
    assert rec.posture_sure[1]


def test_standing_still_is_standing():
    rec = ActionRecognizer()
    for i in range(20):
        k = _body(200, 100, 300)
        d = Detection(1, (150, 100, 250, 400), 0.9, k)
        rec([d], 1000 + i / 10)
    assert d.action == "standing"


def test_seated_with_legs_stretched_out_is_not_lying():
    # wide box from legs stretched forward, but the torso is upright
    rec = ActionRecognizer()
    for i in range(20):
        k = _seated()
        k[13] = (290, 235, 0.9); k[14] = (295, 235, 0.9); k[15] = (380, 240, 0.9); k[16] = (385, 240, 0.9)
        d = Detection(1, _box(k), 0.9, k)
        rec([d], 1000 + i / 10)
    assert d.action != "lying"


def test_lying_on_the_floor_is_lying():
    rec = ActionRecognizer()
    for i in range(20):
        k = np.zeros((17, 3)); k[:, 2] = 0.9
        xs = {0: 100, 5: 140, 6: 140, 7: 180, 8: 180, 9: 220, 10: 220, 11: 240, 12: 240, 13: 320, 14: 320, 15: 400, 16: 400}
        for j, x in xs.items():
            k[j, 0], k[j, 1] = x, 300 + (5 if j % 2 else -5)
        d = Detection(1, (90, 280, 410, 320), 0.9, k)
        rec([d], 1000 + i / 10)
    assert d.action == "lying"


def test_hand_quickly_to_the_neck_is_not_punching():
    # fast wrist movement above the hips, but the hand ends at the neck (holding the neck in pain)
    rec = ActionRecognizer()
    labels = []
    for i in range(30):
        k = _body(200, 100, 200)
        neck = (200.0, 100 + 0.2 * 200)
        if i % 2:
            k[9, :2] = (neck[0] - 8, neck[1] + 5)
        else:
            k[9, :2] = (neck[0] - 30, neck[1] + 45)
        k[10, :2] = k[9, :2]
        d = Detection(1, (150, 100, 250, 300), 0.9, k)
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    assert "punching" not in labels


def test_clear_geometry_overrides_learned_posture_and_neck_punch():
    from app.ml.learning.live import LearnedActionRecognizer
    r = LearnedActionRecognizer()
    rec = r.rules
    for i in range(10):
        k = _seated()
        rec([Detection(1, _box(k), 0.9, k)], 1000 + i / 10)
    assert r._geometry_wins(1, "sitting", "standing")
    assert r._geometry_wins(1, "sitting", "other")
    assert r._geometry_wins(1, "walking", "lying")
    # hand at the neck: the model's "punching" is not believed
    for i in range(4):
        k = _body(200, 100, 200)
        k[9, :2] = k[10, :2] = (195, 145)
        rec([Detection(2, (150, 100, 250, 300), 0.9, k)], 1001 + i / 10)
    assert r._geometry_wins(2, "standing", "punching")


def test_walking_towards_the_camera_is_walking():
    """2026-12-17 review: only standing/sitting/falling were shown; walking straight at a phone camera barely
    moves the box centre, so it read as standing. Alternating ankles and a growing box both mean walking."""
    rec = ActionRecognizer()
    labels = []
    for i in range(20):
        h = 200 + i * 2  # slowly getting closer
        k = _body(200, 100, h)
        swing = 12 if (i // 2) % 2 else -12
        k[15, 1] += swing; k[16, 1] -= swing
        k[15, 0], k[16, 0] = 190, 210
        d = Detection(1, (150, 100, 250, 100 + h), 0.9, k)
        rec([d], 1000 + i / 5)
        labels.append(d.action)
    assert labels[-1] == "walking", labels


def test_standing_with_feet_still_stays_standing():
    rec = ActionRecognizer()
    rng = np.random.default_rng(0)
    for i in range(20):
        k = _body(200, 100, 300)
        k[:, :2] += rng.normal(0, 1.0, (17, 2))
        d = Detection(1, (150, 100, 250, 400), 0.9, k)
        rec([d], 1000 + i / 5)
    assert d.action == "standing"


def test_head_and_shoulders_view_is_never_lying_or_falling():
    """2026-12-17 live test: a close-up phone view (no hips/knees) produced 35 lying/fall events in 5 minutes."""
    from app.ml.anomaly import AnomalyDetector
    rec, an = ActionRecognizer(), AnomalyDetector()
    labels, events = [], []
    for i in range(30):
        k = _body(200, 100, 200)
        k[11:17, 2] = 0.0  # hips, knees, ankles out of frame
        k[5, 0], k[6, 0] = 120 + (i % 3) * 10, 280  # wide shoulders, drifting
        d = Detection(1, (100, 100, 300, 260 + (i % 4) * 5), 0.9, k)
        rec([d], 1000 + i / 5)
        labels.append(d.action)
        events += an([d], 1000 + i / 5, (640, 480))
    events += an([], 1000 + 31 / 5, (640, 480))
    assert not {"lying", "falling", "sitting"} & set(labels), labels
    assert not [e for e in events if e.type == "fall"]


def _floor_sit(cx=200.0, top=200.0, torso=100.0):
    """Cross-legged on the floor: upright torso, hips at the bottom, knees out to the sides at hip height."""
    k = np.zeros((17, 3)); k[:, 2] = 0.9
    sh_y, hip_y = top + 0.3 * torso, top + 1.3 * torso
    k[0] = (cx, top, 0.9)
    k[5] = (cx - 20, sh_y, 0.9); k[6] = (cx + 20, sh_y, 0.9)
    k[9] = (cx - 25, hip_y - 20, 0.9); k[10] = (cx + 25, hip_y - 20, 0.9)
    k[11] = (cx - 12, hip_y, 0.9); k[12] = (cx + 12, hip_y, 0.9)
    k[13] = (cx - 60, hip_y + 8, 0.9); k[14] = (cx + 60, hip_y + 8, 0.9)
    k[15] = (cx + 15, hip_y + 12, 0.9); k[16] = (cx - 15, hip_y + 12, 0.9)
    return k


def test_sitting_on_the_floor_and_gesturing_is_sitting():
    """2026-12-17 capture: sitting on the floor was called walking (hands moving shifted the box)."""
    rec = ActionRecognizer()
    rec.frame_size = (640, 480)
    labels = []
    for i in range(30):
        k = _floor_sit()
        wave = 60 if i % 2 else -60  # arms waving widen the box from side to side
        k[9, 0] += wave; k[10, 0] += wave
        crossed = 10 if (i // 2) % 2 else -10
        k[15, 0] += crossed; k[16, 0] -= crossed
        d = Detection(1, _box(k), 0.9, k)
        rec([d], 1000 + i / 8)
        labels.append(d.action)
    assert labels[-10:] == ["sitting"] * 10, labels


def _kneel(cx=200.0, top=100.0, torso=100.0):
    """Upright kneeling seen from the front: thighs vertical, knees on the floor, shins hidden behind."""
    k = np.zeros((17, 3)); k[:, 2] = 0.9
    sh_y, hip_y = top + 0.3 * torso, top + 1.3 * torso
    k[0] = (cx, top, 0.9)
    k[5] = (cx - 20, sh_y, 0.9); k[6] = (cx + 20, sh_y, 0.9)
    k[9] = (cx - 20, hip_y - 10, 0.9); k[10] = (cx + 20, hip_y - 10, 0.9)
    k[11] = (cx - 12, hip_y, 0.9); k[12] = (cx + 12, hip_y, 0.9)
    k[13] = (cx - 14, hip_y + 80, 0.9); k[14] = (cx + 14, hip_y + 80, 0.9)
    k[15] = (cx - 20, hip_y + 84, 0.9)  # one shin seen lying flat behind the knee
    k[16, 2] = 0.1                      # the other ankle hidden
    return k


def test_kneeling_is_kneeling_not_standing():
    rec = ActionRecognizer()
    rec.frame_size = (640, 480)
    for i in range(20):
        k = _kneel()
        d = Detection(1, (170, 90, 230, k[13, 1] + 8), 0.9, k)
        rec([d], 1000 + i / 10)
    assert d.action == "kneeling"


def test_standing_cut_off_at_the_knees_is_not_kneeling():
    rec = ActionRecognizer()
    rec.frame_size = (640, 480)
    for i in range(20):
        k = _kneel(top=230)
        d = Detection(1, (170, 220, 230, 480), 0.9, k)  # box runs into the bottom edge of the picture
        rec([d], 1000 + i / 10)
    assert d.action not in ("kneeling", "sitting")


def test_close_shot_growing_fast_is_not_running():
    """2026-12-17 capture: a phone brought close made the box grow fast; that is not running."""
    rec = ActionRecognizer()
    labels = []
    for i in range(15):
        h = 200 * (1.25 ** i)
        k = _body(320, 50, h)
        d = Detection(1, (320 - h / 4, 50, 320 + h / 4, 50 + h), 0.9, k)
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    assert "running" not in labels, labels


def test_running_across_the_picture_is_running():
    rec = ActionRecognizer()
    for i in range(15):
        cx = 100 + 40 * i  # 2 body heights/s at 10 fps for a 200 px person
        k = _body(cx, 100, 200)
        d = Detection(1, (cx - 50, 100, cx + 50, 300), 0.9, k)
        rec([d], 1000 + i / 10)
    assert d.action == "running"


def test_blurred_frame_cannot_start_a_fall_or_a_run():
    rec = ActionRecognizer()
    for i in range(10):
        k = _body(200, 100, 300)
        d = Detection(1, (150, 100, 250, 400), 0.9, k)
        rec([d], 1000 + i / 10)
    assert d.action == "standing"
    for i in range(3):  # smeared frames: the keypoints jump far and low
        k = _body(500 + 100 * i, 300, 100, tilt=80)
        d = Detection(1, (420, 300, 620, 400), 0.9, k)
        d.blurred = True
        rec([d], 1001 + i / 10)
        assert d.action == "standing"


def test_blur_gate_flags_only_frames_much_blurrier_than_usual():
    import cv2
    from app.ml.blur_gate import BlurGate
    rng = np.random.default_rng(1)
    sharp = (rng.random((480, 640, 3)) * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(sharp, (21, 21), 8)
    gate = BlurGate(ratio=0.35)
    flags = []
    for img in [sharp] * 8 + [blurred] + [sharp] * 2 + [blurred] * 8:
        d = Detection(1, (100, 100, 300, 450), 0.9, None)
        gate(img, [d])
        flags.append(d.blurred)
    assert flags[:8] == [False] * 8
    assert flags[8] is True and flags[9] is False
    assert flags[11:16] == [True] * 5
    assert flags[16] is False  # a long blurred stretch becomes the new normal


def test_feet_hidden_is_not_kneeling():
    """2026-12-22 live replay: standing/walking people with hidden feet read as kneeling 14% of the time."""
    rec = ActionRecognizer()
    rec.frame_size = (640, 480)
    for i in range(20):
        k = _kneel()
        k[15, 2] = k[16, 2] = 0.1  # no ankle visible: could just as well be standing behind a desk
        d = Detection(1, (170, 90, 230, k[13, 1] + 8), 0.9, k)
        rec([d], 1000 + i / 10)
    assert d.action != "kneeling"


def test_learned_fall_on_an_upright_torso_is_overruled():
    from app.ml.learning.live import LearnedActionRecognizer
    r = LearnedActionRecognizer()
    for i in range(5):
        k = _body(200, 100, 300)
        k[15, 2] = k[16, 2] = 0.1  # feet unclear: the rules aren't "sure" of the posture
        r.rules([Detection(1, (150, 100, 250, 400), 0.9, k)], 1000 + i / 10)
    assert r._geometry_wins(1, "standing", "falling")
    assert r._geometry_wins(1, "walking", "lying")
    r.rules.torso_tilt[1] = 70.0  # torso horizontal: the model may be right
    assert not r._geometry_wins(1, "standing", "falling")
def test_seated_facing_the_camera_is_sitting():
    """2026-12-22 phone test: sitting on a chair facing the phone was shown as standing."""
    rec = ActionRecognizer()
    rec.frame_size = (1280, 720)
    for i in range(20):
        k = np.zeros((17, 3)); k[:, 2] = 0.9
        cx, top, torso = 600.0, 150.0, 140.0
        sh_y, hip_y = top + 0.3 * torso, top + 1.3 * torso
        k[0] = (cx, top, 0.9)
        k[5] = (cx - 30, sh_y, 0.9); k[6] = (cx + 30, sh_y, 0.9)
        k[9] = (cx - 25, hip_y - 10, 0.9); k[10] = (cx + 25, hip_y - 10, 0.9)
        k[11] = (cx - 18, hip_y, 0.9); k[12] = (cx + 18, hip_y, 0.9)
        k[13] = (cx - 28, hip_y + 0.52 * torso, 0.9); k[14] = (cx + 28, hip_y + 0.53 * torso, 0.9)  # measured, upright seat
        k[15] = (cx - 30, hip_y + 1.37 * torso, 0.9); k[16] = (cx + 30, hip_y + 1.38 * torso, 0.9)
        d = Detection(1, _box(k), 0.9, k)
        rec([d], 1000 + i / 10)
    assert d.action == "sitting"


def test_standing_seen_from_above_is_not_frontal_sitting():
    rec = ActionRecognizer()
    rec.frame_size = (1280, 720)
    for i in range(20):
        k = _body(600, 100, 300)
        k[13:15, 1] = 100 + 0.83 * 300  # high camera: knee 0.8 torso lengths below the hip (measured standing 0.78)
        k[15:17, 1] = 100 + 1.06 * 300
        d = Detection(1, (550, 100, 650, 100 + 1.06 * 300 + 5), 0.9, k)
        rec([d], 1000 + i / 10)
    assert d.action == "standing"


def test_ceiling_fan_sized_box_gets_no_posture():
    """2026-12-22: a ceiling fan (about 40x40 px in a 720p picture) was shown "lying" and raised fall alerts."""
    rec = ActionRecognizer()
    rec.frame_size = (1280, 720)
    for i in range(20):
        k = np.zeros((17, 3)); k[:, 2] = 0.6
        k[:, 0] = np.linspace(600, 640, 17); k[:, 1] = 30 + (np.arange(17) % 3)
        d = Detection(5, (600, 20, 640, 60), 0.6, k)
        rec([d], 1000 + i / 10)
        assert d.action == "unknown"


def test_walking_with_foreshortened_legs_is_not_frontal_sitting():
    """2026-12-22 replay: walking towards a chest-height phone has knee drops of 0.59-0.73 torso lengths."""
    rec = ActionRecognizer()
    rec.frame_size = (1280, 720)
    labels = []
    for i in range(20):
        h = 300.0
        cx = 400 + 15 * i
        k = _body(cx, 100, h)
        k[13:15, 1] = 100 + 0.55 * h + 0.6 * 0.35 * h  # knee 0.6 torso lengths below the hip
        d = Detection(1, (cx - 50, 100, cx + 50, 100 + h), 0.9, k)
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    assert "sitting" not in labels[5:], labels


def _upper(cx, top, h, hip_frac=0.85):
    """Head-to-hips view (legs hidden behind a sofa): no knees or ankles."""
    k = _body(cx, top, h, hip_frac=hip_frac)
    k[13:17, 2] = 0.0
    k[11:13, 1] = top + hip_frac * h
    k[5:7, 1] = top + 0.25 * h
    k[5, 0], k[6, 0] = cx - 0.15 * h, cx + 0.15 * h  # shoulders 0.5 torso lengths apart
    k[9:11, 1] = top + 0.7 * h
    return k


def test_sitting_behind_a_sofa_is_recognised_from_the_upper_body():
    rec = ActionRecognizer()
    rec.frame_size = (1280, 720)
    labels = []
    for i in range(15):
        d = Detection(1, (400, 200, 520, 500), 0.9, _upper(460, 200, 300))
        rec([d], 1000 + i / 5)
        labels.append(d.action)
    assert labels[-1] == "sitting", labels
    assert labels[0] == "unknown"  # not before the hips have been still for a second


def test_standing_close_cut_at_the_thighs_is_not_sitting():
    """2026-12-22 replay: standing close in front of the phone, the box ends at ~90% of the picture."""
    rec = ActionRecognizer()
    rec.frame_size = (720, 1280)
    for i in range(15):
        d = Detection(1, (200, 300, 520, 1150), 0.9, _upper(360, 300, 850))
        rec([d], 1000 + i / 5)
    assert d.action != "sitting"


def test_upper_body_cut_by_the_picture_edge_stays_unknown():
    rec = ActionRecognizer()
    rec.frame_size = (1280, 720)
    for i in range(15):
        d = Detection(1, (400, 420, 520, 719), 0.9, _upper(460, 420, 299))
        rec([d], 1000 + i / 5)
    assert d.action == "unknown"


def test_phone_at_the_ear_is_using_phone_but_holding_the_neck_is_not():
    def run(wrist_y):
        rec = ActionRecognizer()
        rec.frame_size = (1280, 720)
        for i in range(10):
            k = _upper(460, 200, 300)
            k[9] = (450, wrist_y, 0.9)  # one hand raised beside the head
            d = Detection(1, (400, 200, 520, 500), 0.9, k)
            rec([d], 1000 + i / 5)
        return d.action
    torso = 0.6 * 300  # shoulders at 0.25h, hips at 0.85h
    neck_y = 200 + 0.25 * 300
    assert run(neck_y - 0.35 * torso) == "using_phone"
    assert run(neck_y + 0.02 * torso) != "using_phone"  # hand on the neck


def test_hand_on_shoulder_is_touching():
    det = InteractionDetector()
    types = []
    for i in range(12):
        ka = _upper(300, 200, 300)
        kb = _upper(420, 200, 300)
        ka[10] = (400, 200 + 0.3 * 300, 0.9)  # a's right wrist on b's shoulder
        a = Detection(1, (240, 200, 360, 500), 0.9, ka)
        b = Detection(2, (360, 200, 480, 500), 0.9, kb)
        types += [e.type for e in det([a, b], 1000 + i / 5)]
    assert "touching" in types
    det2 = InteractionDetector()
    types2 = []
    for i in range(12):
        a = Detection(1, (240, 200, 360, 500), 0.9, _upper(300, 200, 300))
        b = Detection(2, (360, 200, 480, 500), 0.9, _upper(420, 200, 300))
        types2 += [e.type for e in det2([a, b], 1000 + i / 5)]
    assert "touching" not in types2


def test_very_sure_model_lying_wins_over_upright_looking_rules():
    """2026-12-22: lying with the feet towards a low phone: rules saw standing/hands_up, the model lying 0.9+."""
    from app.ml.learning.live import MODEL_SURE_FRAMES, LearnedActionRecognizer
    r = LearnedActionRecognizer()
    r.rules.torso_tilt[1] = 10.0
    r.rules.posture_sure[1] = True
    assert r._geometry_wins(1, "standing", "lying")  # a brief or unsure model guess is still overruled
    r.sure_down[1] = MODEL_SURE_FRAMES
    assert not r._geometry_wins(1, "standing", "lying")
    assert not r._geometry_wins(1, "hands_up", "lying")
    assert r._geometry_wins(1, "running", "lying")


def _run(frames, fs=(1280, 720)):
    rec = ActionRecognizer()
    rec.frame_size = fs
    labels = []
    for i, (bbox, k) in enumerate(frames):
        d = Detection(1, bbox, 0.9, k)
        rec([d], 1000 + i / 10)
        labels.append(d.action)
    return labels


def _squat(cx, top, h):
    """Box spans [top, top+h]; shoulders at top+0.2h, hips at 0.55h, knees at hip level, feet below."""
    k = _body(cx, top, h)
    torso = 0.35 * h
    hip = top + 0.55 * h
    k[13:15, 1] = hip + 0.05 * torso
    k[13, 0], k[14, 0] = cx - 0.4 * torso, cx + 0.4 * torso
    k[15:17, 1] = hip + 0.6 * torso
    return k


def test_squatting_is_recognised():
    labels = _run([((400, 300, 500, 300 + 160), _squat(450, 300, 160))] * 12)
    assert labels[-1] == "squatting", labels


def test_bending_forward_is_picking_up():
    frames = []
    for _ in range(12):
        h = 240.0
        k = _body(450, 200, h)
        hip = 200 + 0.55 * h
        k[5:7, 0] = 450 + 0.3 * h  # shoulders far forward: torso ~60 degrees
        k[5:7, 1] = hip - 0.17 * h
        k[0] = (450 + 0.4 * h, hip - 0.15 * h, 0.9)
        frames.append(((400, 200, 560, 200 + h), k))
    labels = _run(frames)
    assert labels[-1] == "picking_up", labels


def test_jump_is_recognised_and_standing_still_is_not():
    frames = []
    for i in range(14):
        lift = 45.0 if i in (6, 7) else 20.0 if i in (5, 8) else 0.0
        top = 200 - lift
        frames.append(((400, top, 500, top + 300), _body(450, top, 300)))
    labels = _run(frames)
    assert "jumping" in labels[6:], labels
    still = _run([((400, 200, 500, 500), _body(450, 200, 300))] * 14)
    assert "jumping" not in still


def test_kick_is_recognised_but_walking_is_not():
    frames = []
    for i in range(10):
        k = _body(450, 200, 300)
        if i in (6, 7):
            k[16] = (520, 200 + 0.6 * 300, 0.9)  # right foot swung up to hip height
        frames.append(((400, 200, 540, 500), k))
    labels = _run(frames)
    assert "kicking" in labels, labels
    walk = []
    for i in range(20):
        k = _body(400 + 10 * i, 200, 300)
        k[15, 0] += 20 * (1 if i % 2 else -1)
        k[16, 0] -= 20 * (1 if i % 2 else -1)
        walk.append(((350 + 10 * i, 200, 450 + 10 * i, 500), k))
    assert "kicking" not in _run(walk)
