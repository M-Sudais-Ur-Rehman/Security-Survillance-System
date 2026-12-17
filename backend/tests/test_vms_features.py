import cv2
import numpy as np

from app.camera.privacy import PrivacyFilter
from app.camera.tamper import TamperDetector
from app.ml.reid import GlobalReID
from app.ml.types import Detection


def _scene(seed=0, shift=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((240, 320, 3), np.uint8)
    for _ in range(40):  # textured "room"
        x, y = rng.integers(0, 300), rng.integers(0, 220)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + 30, int(y) + 20), [int(c) for c in rng.integers(30, 255, 3)], -1)
    return np.roll(img, shift, axis=1)


def _run(td, frames):
    out = []
    for t, img in frames:
        out += [(round(t), e.type) for e in td.update(img, t)]
    return out


def test_tamper_quiet_on_static_scene_then_detects_cover():
    td = TamperDetector()
    base = _scene()
    frames = [(t * 0.5, base) for t in range(60)]                                # 30 s normal
    frames += [(30 + t * 0.5, np.full_like(base, 20)) for t in range(20)]        # 10 s covered
    frames += [(40 + t * 0.5, base) for t in range(10)]                          # uncovered
    ev = _run(td, frames)
    assert [e for _, e in ev] == ["covered", "cleared"]


def test_tamper_defocus_and_moved_and_relearn():
    td = TamperDetector(relearn=10)
    base = _scene()
    ev = _run(td, [(t * 0.5, base) for t in range(40)] +
              [(20 + t * 0.5, cv2.GaussianBlur(base, (0, 0), 8)) for t in range(16)] +
              [(28 + t * 0.5, base) for t in range(10)])
    assert [e for _, e in ev] == ["defocused", "cleared"]
    td2 = TamperDetector(relearn=10)
    other = _scene(seed=5)
    ev = _run(td2, [(t * 0.5, base) for t in range(40)] + [(20 + t * 0.5, other) for t in range(60)])
    assert [e for _, e in ev][:2] == ["moved", "cleared"]   # alarm, then the new view is accepted


def test_tamper_phone_ignores_motion():
    td = TamperDetector(check_moved=False)
    ev = _run(td, [(t * 0.5, _scene()) for t in range(40)] + [(20 + t * 0.5, _scene(seed=9)) for t in range(30)])
    assert ev == []


def test_privacy_zone_and_face_blur():
    img = _scene()
    pf = PrivacyFilter([[[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]], "unknown")
    out = pf.mask_zones(img)
    assert out[:110, :150].max() == 0 and out[130:, 170:].max() > 0
    dets = [{"face_bbox": [0.6, 0.6, 0.8, 0.8], "person_id": None}, {"face_bbox": [0.1, 0.6, 0.2, 0.8], "person_id": 3}]
    boxes = pf.faces_to_blur(dets)
    assert boxes == [[0.6, 0.6, 0.8, 0.8]]          # enrolled person is not blurred in "unknown" mode
    pix = PrivacyFilter.pixelate(img.copy(), boxes)
    assert not np.array_equal(pix[150:190, 200:250], img[150:190, 200:250])
    assert PrivacyFilter([], "all").faces_to_blur(dets) == [d["face_bbox"] for d in dets]


def _det(tid, emb, person=None):
    d = Detection(track_id=tid, bbox=(0, 0, 50, 120), conf=0.9, source="face")
    d.face_embedding = emb
    d.person_id = person
    return d


def test_reid_links_same_face_across_cameras_not_others():
    rng = np.random.default_rng(1)
    alice = rng.normal(size=512); alice /= np.linalg.norm(alice)
    bob = rng.normal(size=512); bob /= np.linalg.norm(bob)
    noisy = lambda v: (v + 0.03 * rng.normal(size=512)) / np.linalg.norm(v + 0.03 * rng.normal(size=512))  # noqa: E731
    r = GlobalReID()
    for t in range(3):
        r.observe(1, "gate", [_det(1, noisy(alice))], None, 100 + t)
    events = []
    for t in range(3):
        events += r.observe(2, "lobby", [_det(7, noisy(alice)), _det(8, noisy(bob))], None, 200 + t)
    assert [(e.type, e.data["global_id"], e.data["from_name"]) for e in events] == [("seen_again", "G1", "gate")]
    people = r.recent(10**9)
    assert len(people) == 2 and {s["device_name"] for s in people[-1]["sightings"]} | {s["device_name"] for s in people[0]["sightings"]} >= {"gate", "lobby"}


def test_auto_login_only_when_auth_disabled(monkeypatch):
    from fastapi.testclient import TestClient
    from app.config import settings
    from app.main import app
    with TestClient(app) as c:
        assert c.post("/api/auth/auto").status_code == 404
        monkeypatch.setattr(settings, "auth_disabled", True)
        r = c.post("/api/auth/auto")
        assert r.status_code == 200 and r.json()["user"]["role"] == "admin"
        assert c.get("/api/auth/me", headers={"Authorization": f"Bearer {r.json()['access_token']}"}).status_code == 200
