import numpy as np

from app.ml.types import DetectedEvent, Detection
from app.services.fusion import FusionEngine, WearableInfo

T0 = 1_000_000.0


def walking(t):  # walk / stand alternating every 4 s
    return int((t - T0) // 4) % 2 == 0


class FakeWearer:
    def __init__(self, pattern):
        self.series = []
        self.pattern = pattern

    def advance(self, t):
        self.series.append((t, 0.3 if self.pattern(t) else 0.01))

    def motion(self, since):
        return [s for s in self.series if s[0] >= since]


def det(tid, x, action="walking", person_id=None):
    return Detection(track_id=tid, bbox=(x, 100, x + 50, 300), conf=0.9, action=action, person_id=person_id)


def simulate(engine, wearer, seconds=24, cam=10, fps=5, events_at=None):
    xa = xb = 100.0
    msgs = []
    t = T0
    rng = np.random.default_rng(0)
    for k in range(int(seconds * fps)):
        t = T0 + k / fps
        if k % (fps // 2 or 1) == 0:
            wearer.advance(t)
        xa += (40 if walking(t) else 0) / fps + rng.normal(0, 1)
        xb += (0 if walking(t) else 40) / fps + rng.normal(0, 1)
        evs = events_at(t) if events_at else []
        _, m = engine.observe_camera(cam, [det(1, xa), det(2, xb)], evs, now=t)
        msgs += m
    return msgs, t


def test_motion_correlation_links_the_right_track():
    eng = FusionEngine()
    wearer = FakeWearer(walking)
    eng.register_wearable(WearableInfo(5, "Guard A", motion=wearer.motion))
    msgs, _ = simulate(eng, wearer)
    link = eng.links[5]
    assert (link.camera_id, link.track_id, link.method) == (10, 1, "motion")
    assert msgs and msgs[0]["type"] == "fusion_link" and msgs[0]["linked"]


def test_face_link_and_annotation():
    eng = FusionEngine()
    eng.register_wearable(WearableInfo(5, "Guard A", person_id=7, person_name="Ali"))
    dets = [det(3, 100, person_id=7), det(4, 300)]
    eng.observe_camera(10, dets, [], now=T0)
    assert eng.links[5].method == "face" and eng.links[5].track_id == 3
    assert dets[0].wearer_name == "Ali" and dets[0].to_msg(640, 480)["wearable_id"] == 5
    assert dets[1].wearable_id is None
    # link expires when the track disappears
    _, msgs = eng.observe_camera(10, [det(4, 300)], [], now=T0 + 11)
    assert 5 not in eng.links and msgs[0]["linked"] is False


def test_body_camera_never_links_its_own_wearer():
    eng = FusionEngine()
    eng.register_wearable(WearableInfo(10, "Bodycam", person_id=7))
    eng.observe_camera(10, [det(3, 100, person_id=7)], [], now=T0)
    assert not eng.links


def _linked_engine():
    eng = FusionEngine()
    wearer = FakeWearer(lambda t: True)
    eng.register_wearable(WearableInfo(5, "Guard A", person_id=7, person_name="Ali", motion=wearer.motion))
    eng.observe_camera(10, [det(3, 100, person_id=7)], [], now=T0)
    return eng, wearer


def test_fall_confirmed_imu_after_camera():
    eng, _ = _linked_engine()
    cam_fall = DetectedEvent("anomaly", "fall", 0.8, 3)
    fused, _ = eng.observe_camera(10, [det(3, 100, "lying", 7)], [cam_fall], now=T0 + 10)
    assert not fused
    offset = 500.0  # device clock is 500 s behind the server
    imu_fall = DetectedEvent("imu", "fall", 0.9, data={"t_impact": T0 + 9.5 - offset, "peak_g": 4})
    out = eng.observe_wearable_events(5, [imu_fall], offset, now=T0 + 12)
    assert len(out) == 1
    cam_id, ev = out[0]
    assert cam_id == 10 and ev.type == "fall_confirmed" and ev.confidence > 0.95 and ev.person_id == 7
    assert eng.tick(T0 + 30) == []  # resolved, so no dispute later


def test_fall_confirmed_camera_after_imu():
    eng, _ = _linked_engine()
    imu_fall = DetectedEvent("imu", "fall", 0.9, data={"t_impact": T0 + 10, "peak_g": 4})
    assert eng.observe_wearable_events(5, [imu_fall], 0.0, now=T0 + 12.5) == []
    fused, _ = eng.observe_camera(10, [det(3, 100, "falling", 7)], [DetectedEvent("action", "falling", 0.7, 3)], now=T0 + 13)
    assert [e.type for e in fused] == ["fall_confirmed"]


def test_camera_fall_disputed_by_moving_wearer():
    eng, wearer = _linked_engine()
    for k in range(40):
        wearer.advance(T0 + 5 + k * 0.5)
    eng.observe_camera(10, [det(3, 100, "lying", 7)], [DetectedEvent("anomaly", "fall", 0.8, 3)], now=T0 + 10)
    assert eng.tick(T0 + 12) == []
    out = eng.tick(T0 + 17)
    assert [(c, e.type) for c, e in out] == [(10, "fall_disputed")]


def test_unrelated_far_wearer_not_matched():
    eng = FusionEngine()
    eng.register_wearable(WearableInfo(5, "Far", motion=lambda s: [], position=lambda: (33.70, 73.05)))
    eng.register_camera(10, position=lambda: (33.60, 73.05))  # ~11 km away
    eng.observe_wearable_events(5, [DetectedEvent("imu", "fall", 0.9, data={"t_impact": T0})], 0.0, now=T0 + 2)
    fused, _ = eng.observe_camera(10, [det(3, 100)], [DetectedEvent("anomaly", "fall", 0.8, 3)], now=T0 + 3)
    assert fused == []


def test_motion_link_tolerates_clock_lag():
    eng = FusionEngine()
    lagged = FakeWearer(lambda t: walking(t - 0.8))  # wearable timestamps 0.8 s late
    eng.register_wearable(WearableInfo(5, "Guard A", motion=lagged.motion))
    simulate(eng, lagged)
    assert eng.links[5].track_id == 1


def test_one_wearer_per_track():
    eng = FusionEngine()
    eng.register_wearable(WearableInfo(5, "A", person_id=7))
    eng.register_wearable(WearableInfo(6, "B"))
    eng.observe_camera(10, [det(3, 100, person_id=7)], [], now=T0)
    eng.set_manual_link(6, 10, 3)  # operator overrides: manual (1.0) beats face (0.95)
    _, msgs = eng.observe_camera(10, [det(3, 100, person_id=7)], [], now=T0 + 1)
    assert eng.links[6].track_id == 3 and 5 not in eng.links
    assert {(m["wearable_id"], m["linked"]) for m in msgs} == {(5, False), (6, True)}


def test_link_survives_tracker_id_switch():
    eng = FusionEngine()
    eng.register_wearable(WearableInfo(5, "A", person_id=7))
    eng.observe_camera(10, [det(3, 100, person_id=7), det(4, 400)], [], now=T0)
    eng.observe_camera(10, [det(3, 104), det(4, 400)], [], now=T0 + 0.2)
    eng.observe_camera(10, [det(4, 400)], [], now=T0 + 0.4)  # occluded
    _, msgs = eng.observe_camera(10, [det(9, 110), det(4, 400)], [], now=T0 + 1.0)  # re-appears as track 9
    assert eng.links[5].track_id == 9
    assert any(m.get("reason") == "track_id_switch" for m in msgs)
