"""Person identification + duplicate-id detection (app/ml/reid.py, app/services/identities.py,
app/api/identities.py). Face embeddings are synthetic unit vectors: the logic, not the face model,
is under test here (scripts/benchmark_identity.py measures the real model on LFW)."""
import numpy as np
from fastapi.testclient import TestClient

from app.config import settings
from app.ml.reid import GlobalReID
from app.ml.types import Detection

RNG = np.random.default_rng(7)


import pytest


@pytest.fixture(autouse=True)
def _no_assign_delay(monkeypatch):
    """Most tests check matching logic, not the waiting time before a new number (tested on its own below)."""
    monkeypatch.setattr(settings, "reid_assign_delay_s", 0.0)


class _NoBody:
    session = None

    def __call__(self, crops):
        return []


def person():
    v = RNG.normal(size=512)
    return v / np.linalg.norm(v)


def noisy(v, s=0.03):
    x = v + s * RNG.normal(size=512)
    return x / np.linalg.norm(x)


def blend(a, b, w):
    x = w * a + (1 - w) * b
    return x / np.linalg.norm(x)


def det(tid, emb=None, pid=None, name=None):
    d = Detection(track_id=tid, bbox=(10, 10, 60, 130), conf=0.9, source="face")
    d.face_embedding, d.person_id, d.person_name = emb, pid, name
    return d


def see(r, dev, tid, v, t0, n=3, **kw):
    ev = []
    for i in range(n):
        ev += r.observe(dev, f"cam{dev}", [det(tid, noisy(v), **kw)], None, t0 + i)
    return ev


def new_reid():
    return GlobalReID(body=_NoBody())


def test_same_person_keeps_id_after_days_and_across_cameras():
    r = new_reid()
    alice, bob = person(), person()
    see(r, 1, 1, alice, 1000)
    see(r, 1, 2, bob, 1000)
    ev = see(r, 2, 5, alice, 1000 + 3 * 86400)          # three days later, another camera
    assert [e.data["global_id"] for e in ev] == ["G1"]
    assert sorted(g.gid for g in r.ids.values()) == [1, 2]
    assert {s.device_id for s in r.get(1).sightings} == {1, 2}


def test_people_seen_together_are_never_merged():
    r = new_reid()
    alice, bob = person(), person()
    for i in range(3):  # Alice and Bob together in one frame -> known to be different
        r.observe(1, "gate", [det(1, noisy(alice)), det(2, noisy(bob))], None, 100 + i)
    assert 2 in r.get(1).distinct and 1 in r.get(2).distinct
    r.get(2).face_sig = noisy(alice, 0.01)  # even if their face signatures later look alike (twins)
    assert r.scan_duplicates(200) == []
    assert r.get(1) is not r.get(2) and not r.drain_conflicts()


def test_scan_auto_merges_strong_and_queues_weaker_duplicates():
    r = new_reid()
    a, b, c, d = (r._new(10) for _ in range(4))
    base = person()
    a.face_sig, b.face_sig = base, noisy(base, 0.01)                 # same person, two ids
    other = person()
    c.face_sig, d.face_sig = other, blend(other, person(), 0.37)      # similar, not certain
    s_cd = float(c.face_sig @ d.face_sig)
    assert settings.identity_duplicate_threshold <= s_cd < settings.identity_automerge_threshold
    actions = r.scan_duplicates(20)
    assert actions == [{"kind": "auto_merged", "keep": a.gid, "absorbed": b.gid, "score": actions[0]["score"]}]
    assert r.get(b.gid) is a and r.resolve(b.gid) == a.gid
    queued = [x for x in r.drain_conflicts() if x["kind"] == "duplicate_id"]
    assert [(x["identity_a"], x["identity_b"]) for x in queued] == [(c.gid, d.gid)]
    # the operator says they are different: never queued again
    r.mark_distinct(c.gid, d.gid)
    r._conflict_seen.clear()
    r.scan_duplicates(30)
    assert not [x for x in r.drain_conflicts() if x["kind"] == "duplicate_id"]


def test_enrolled_person_under_two_ids_merges_but_clash_when_seen_together():
    r = new_reid()
    alice = person()
    see(r, 1, 1, alice, 100, pid=5, name="Alice")
    g2 = r._new(150)
    g2.person_id = 5
    r.scan_duplicates(200)
    assert len([g for g in r.ids.values() if g.person_id == 5]) == 1
    # two tracks recognised as the same enrolled person in one frame
    r2 = new_reid()
    imposter = person()
    for i in range(3):
        r2.observe(1, "gate", [det(1, noisy(alice), pid=5, name="Alice"), det(2, noisy(imposter), pid=5, name="Alice")],
                   None, 100 + i)
    assert "identity_clash" in {c["kind"] for c in r2.drain_conflicts()}


def test_simultaneous_and_impossible_travel_use_camera_positions():
    r = new_reid()
    alice = person()
    r.positions = {1: (24.8600, 67.0000), 2: (24.8601, 67.0001), 3: (24.9600, 67.1000)}  # 2 is next to 1, 3 is ~15 km away
    see(r, 1, 1, alice, 100)
    for i in range(3):  # same moment on camera 2 (overlapping view) and camera 3 (far)
        r.observe(1, "cam1", [det(1, noisy(alice))], None, 103 + i)
        r.observe(2, "cam2", [det(7, noisy(alice))], None, 103 + i)
    assert not r.drain_conflicts()
    for i in range(3):
        r.observe(1, "cam1", [det(1, noisy(alice))], None, 106 + i)
        r.observe(3, "cam3", [det(8, noisy(alice))], None, 106 + i)
    c = r.drain_conflicts()
    got = {(x["kind"], x["severity"], x["device_a"], x["device_b"]) for x in c}
    assert ("simultaneous", "high", 1, 3) in got and all(d == 3 for *_, d in got)  # never the overlapping 1-2 pair
    # impossible travel: camera 1, then 60 s later camera 3 (15 km)
    r2 = new_reid()
    r2.positions = r.positions
    see(r2, 1, 1, alice, 100)
    see(r2, 3, 2, alice, 170)
    c = r2.drain_conflicts()
    assert c and c[0]["kind"] == "impossible_travel" and c[0]["data"]["speed_mps"] > 100


def test_split_and_merge_round_trip():
    r = new_reid()
    alice = person()
    see(r, 1, 1, alice, 100)
    see(r, 2, 2, alice, 200)
    g = r.get(1)
    assert len(g.sightings) == 2
    new = r.split(1, [g.sightings[1].sid], now=1000)
    assert [s.device_id for s in new.sightings] == [2] and [s.device_id for s in g.sightings] == [1]
    assert new.gid in g.distinct and new.face_sig is not None
    r.scan_duplicates(1001)  # distinct: not merged back although the faces agree
    assert r.get(new.gid) is new
    merged = r.merge(1, new.gid)
    assert merged.gid == 1 and len(merged.sightings) == 2 and r.resolve(new.gid) == 1


def test_device_clone_needs_ping_pong_not_a_single_handover():
    from app.ml.reid import get_reid
    from app.services import identities as svc
    get_reid().drain_conflicts()
    svc.note_connection(77, "badge", "10.0.0.5", False, now=1000)
    svc.note_connection(77, "badge", "100.64.0.9", True, now=1010)   # Wi-Fi -> mobile data
    assert not get_reid().drain_conflicts()
    for i, host in enumerate(["10.0.0.5", "100.64.0.9", "10.0.0.5"]):
        svc.note_connection(77, "badge", host, True, now=1020 + i)
    assert [c["kind"] for c in get_reid().drain_conflicts()] == ["device_clone"]


def test_wearable_mismatch_and_identity_device_link():
    from app.services.fusion import FusionEngine, Link, WearableInfo
    from app.services.identities import check_wearables
    r = new_reid()
    bob = person()
    see(r, 1, 3, bob, 100, pid=2, name="Bob")
    fe = FusionEngine()
    fe.wearables[50] = WearableInfo(device_id=50, name="Alice's band", person_id=1, person_name="Alice")
    fe.links[50] = Link(50, 1, 3, "motion", 0.8, 100, 102)
    check_wearables(r, fe, now=103)
    c = r.drain_conflicts()
    assert [(x["kind"], x["person_a"], x["person_b"]) for x in c] == [("wearable_mismatch", 1, 2)]
    assert r.get(1).wearable_ids == {50}


def _login(c):
    tok = c.post("/api/auth/login", data={"username": "admin", "password": "admin123"}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def test_identity_api_persistence_and_operator_tools():
    from app.main import app
    from app.ml import reid as reid_mod
    from app.services import identities as svc
    import time
    T = time.time() - 3600
    with TestClient(app) as c:
        h = _login(c)
        r = reid_mod.get_reid()
        alice, bob = person(), person()
        see(r, 1, 1, alice, T + 0)
        see(r, 2, 2, bob, T + 100)
        see(r, 2, 3, alice, T + 200)
        ga = r.get(1).gid if r.get(1) else None
        items = c.get("/api/identities", headers=h).json()["items"]
        assert {i["id"] for i in items} >= {1, 2}
        assert c.patch("/api/identities/G1", json={"name": "Visitor in red"}, headers=h).json()["name"] == "Visitor in red"
        assert c.get("/api/identities?q=red", headers=h).json()["total"] == 1
        detail = c.get("/api/identities/1", headers=h).json()
        assert detail["display_name"] == "Visitor in red" and len(detail["sightings"]) == 2
        # split the second sighting off, then merge it back via a conflict resolution
        sid = sorted(s["id"] for s in detail["sightings"])[1]
        new = c.post("/api/identities/1/split", json={"sighting_ids": [sid]}, headers=h).json()["new"]
        assert new["sighting_count"] == 1
        assert c.post("/api/identities/merge", json={"keep": 1, "absorb": [new["id"]]}, headers=h).status_code == 200
        assert c.get(f"/api/identities/{new['id']}", headers=h).json()["id"] == 1  # alias resolves
        # a queued duplicate -> operator says "different people"
        g3 = r._new(T + 300)
        g3.face_sig = blend(bob, person(), 0.37)
        r.scan_duplicates(T + 301)
        svc.flush()
        conflicts = c.get("/api/identities/conflicts", headers=h).json()
        dup = [x for x in conflicts if x["kind"] == "duplicate_id"]
        assert dup and {dup[0]["identity_a"]["id"], dup[0]["identity_b"]["id"]} == {2, g3.gid}
        assert c.post(f"/api/identities/conflicts/{dup[0]['id']}/resolve", json={"action": "distinct"},
                      headers=h).json()["status"] == "distinct"
        assert g3.gid in r.get(2).distinct
        stats = c.get("/api/identities/stats", headers=h).json()
        assert stats["identities"] >= 3 and stats["named"] >= 1
        # enrol an identity as a known person (no face model in tests: stored signatures are used)
        res = c.post("/api/identities/2/enroll", json={"name": "Bob"}, headers=h)
        assert res.status_code == 200, res.text
        assert r.get(2).person_id == res.json()["person_id"]
        assert c.delete(f"/api/identities/{g3.gid}", headers=h).json()["ok"]
        assert c.get(f"/api/identities/{g3.gid}", headers=h).status_code == 404
        svc.flush()
    # a fresh registry (server restart) gets the same identities back and continues the numbering
    fresh = new_reid()
    assert svc.load(fresh) >= 2
    assert fresh.get(1).name == "Visitor in red" and fresh.next_gid > max(fresh.ids)
    ev = see(fresh, 4, 1, alice, T + 400)
    assert ev and ev[0].data["global_id"] == "G1"
    assert ga == 1


def test_unnamed_person_without_face_still_gets_a_number():
    """2026-12-17 review: people with their back to the camera (no face, no body model) had no number."""
    r = new_reid()
    d = None
    for i in range(6):
        d = det(4)
        r.observe(1, "cam1", [d], None, 2000 + i * 0.2)
    assert d.global_id == "G1"


def test_returning_person_gets_the_same_number_back():
    """Numbered first without evidence, then the face shows: the person seen earlier keeps their number."""
    r = new_reid()
    alice = person()
    see(r, 1, 1, alice, 1000)                              # G1, seen with face, then leaves
    for i in range(6):                                     # comes back, back to the camera at first
        r.observe(1, "cam1", [det(9)], None, 1100 + i * 0.2)
    assert r.tracks[(1, 9)].provisional
    d = None
    for i in range(3):                                     # turns round
        d = det(9, noisy(alice))
        r.observe(1, "cam1", [d], None, 1102 + i * 0.2)
    assert d.global_id == "G1"
    assert [g.gid for g in r.ids.values()] == [1]


def test_face_only_detection_on_a_body_is_the_same_person():
    """Close to the phone the face detector and YOLO both report one person: it must stay one number."""
    r = new_reid()
    alice = person()
    gids = set()
    for i in range(6):
        body = Detection(track_id=1, bbox=(100, 50, 300, 300), conf=0.9, source="body")
        face = Detection(track_id=1_000_001, bbox=(150, 40, 250, 150), conf=0.9, source="face")
        face.face_embedding = noisy(alice)
        r.observe(1, "cam1", [body, face], None, 3000 + i * 0.2)
        gids.add(body.global_id)
        assert face.global_id is None
    assert gids - {None} == {"G1"}
    assert len(r.ids) == 1


def test_body_match_when_the_face_is_too_weak_to_match():
    """A returning person seen far away: their face embedding matches nobody, but the body does."""
    from app.ml.reid import _Track
    r = new_reid()
    g = r._new(1000)
    body = RNG.normal(size=256); body /= np.linalg.norm(body)
    g.body_sig, g.last_seen = body, 1000
    g.face_sig = person()
    t = _Track(faces=[noisy(blend(g.face_sig, person(), 0.3), 0.05) for _ in range(3)],
               bodies=[body + 0.01 * RNG.normal(size=256) for _ in range(3)])
    gid, score, via, info = r._match(t, set(), 1010)
    assert (gid, via) == (g.gid, "body"), info
    # but a face that clearly belongs to someone else vetoes the body match
    t2 = _Track(faces=[noisy(-g.face_sig, 0.01) for _ in range(3)], bodies=t.bodies)
    assert r._match(t2, set(), 1010)[0] is None


def test_tracker_split_keeps_the_number():
    """One person, the tracker loses them for a moment and starts a new track nearby: same number."""
    r = new_reid()
    for i in range(6):
        r.observe(1, "cam1", [Detection(track_id=1, bbox=(100, 50, 160, 250), conf=0.9)], None, 4000 + i * 0.2)
    first = r.tracks[(1, 1)].gid
    d = Detection(track_id=2, bbox=(110, 55, 170, 255), conf=0.9)
    r.observe(1, "cam1", [d], None, 4000 + 6 * 0.2 + 0.8)
    assert d.global_id == f"G{first}"
    # far away and later = not continuity
    d3 = Detection(track_id=3, bbox=(500, 50, 560, 250), conf=0.9)
    for i in range(6):
        r.observe(1, "cam1", [d3], None, 4010 + i * 0.2)
    assert d3.global_id != f"G{first}"


def test_continuity_number_dropped_when_the_face_is_someone_else():
    """2026-12-22: one person left a seat and a friend sat down in the same place within a second; the friend
    got the first person's number. Once the new track shows a face that clearly isn't theirs, it is dropped."""
    r = new_reid()
    a, b = person(), person()
    for i in range(6):
        d = Detection(track_id=1, bbox=(100, 50, 160, 250), conf=0.9)
        d.face_embedding = noisy(a)
        r.observe(1, "cam1", [d], None, 5000 + i * 0.2)
    first = r.tracks[(1, 1)].gid
    sig_before = r.ids[first].face_sig.copy()
    labels = []
    for i in range(6):
        d = Detection(track_id=2, bbox=(105, 52, 165, 252), conf=0.9)
        d.face_embedding = noisy(b)
        r.observe(1, "cam1", [d], None, 5002 + i * 0.2)
        labels.append(d.global_id)
    assert labels[0] == f"G{first}"  # by position at first
    assert labels[-1] != f"G{first}"  # then the face shows it's someone else
    assert float(r.ids[first].face_sig @ sig_before) > 0.99  # and the friend's face never reshaped the identity


def test_continuity_number_kept_when_the_face_agrees():
    r = new_reid()
    a = person()
    for i in range(6):
        d = Detection(track_id=1, bbox=(100, 50, 160, 250), conf=0.9)
        d.face_embedding = noisy(a)
        r.observe(1, "cam1", [d], None, 6000 + i * 0.2)
    first = r.tracks[(1, 1)].gid
    for i in range(6):
        d = Detection(track_id=2, bbox=(105, 52, 165, 252), conf=0.9)
        d.face_embedding = noisy(a)
        r.observe(1, "cam1", [d], None, 6002 + i * 0.2)
    assert d.global_id == f"G{first}"


def _kp(head=True, n=17):
    k = np.zeros((17, 3))
    k[:, 2] = 0.0
    k[:n, 2] = 0.9
    if not head:
        k[0:5, 2] = 0.0
    return k


def test_arm_fragment_without_a_head_gets_no_number():
    r = new_reid()
    d = None
    for i in range(10):
        k = _kp(head=False, n=11)  # shoulders/elbows/wrists only... and fewer than 6 visible
        k[5:11, 2] = 0.0
        k[9:11, 2] = 0.9
        d = Detection(track_id=1, bbox=(0, 0, 200, 300), conf=0.9, keypoints=k)
        r.observe(1, "cam1", [d], None, 7000 + i * 0.2)
    assert d.global_id is None


def test_continuity_not_used_when_someone_else_is_right_there():
    """Two people side by side: one track ends, a new one starts there. It may be the neighbour's second box,
    so the number isn't handed over by position."""
    r = new_reid()
    for i in range(6):
        r.observe(1, "cam1", [Detection(track_id=1, bbox=(100, 50, 160, 250), conf=0.9),
                              Detection(track_id=2, bbox=(170, 50, 230, 250), conf=0.9)], None, 8000 + i * 0.2)
    first = r.tracks[(1, 1)].gid
    d = Detection(track_id=3, bbox=(105, 52, 165, 252), conf=0.9)
    r.observe(1, "cam1", [d, Detection(track_id=2, bbox=(170, 50, 230, 250), conf=0.9)], None, 8002)
    assert d.global_id != f"G{first}"


def test_duplicate_boxes_of_one_person_are_not_marked_different_people():
    r = new_reid()
    for i in range(6):
        r.observe(1, "cam1", [Detection(track_id=1, bbox=(100, 50, 200, 300), conf=0.9),
                              Detection(track_id=2, bbox=(105, 55, 195, 290), conf=0.9)], None, 9000 + i * 0.2)
    a, b = r.tracks[(1, 1)].gid, r.tracks[(1, 2)].gid
    assert a != b and b not in r.ids[a].distinct


def test_continuity_number_without_a_face_is_corrected_when_the_face_matches_someone():
    """1406 replay: a friend (never showed a face) left, the user walked in at once and took the friend's
    number. When the user's face shows and matches their own earlier number, the track switches to it."""
    r = new_reid()
    me = person()
    for i in range(6):  # the user, seen earlier with a face
        d = Detection(track_id=1, bbox=(600, 50, 660, 250), conf=0.9)
        d.face_embedding = noisy(me)
        r.observe(1, "cam1", [d], None, 9500 + i * 0.2)
    mine = r.tracks[(1, 1)].gid
    for i in range(6):  # the friend, no face
        r.observe(1, "cam1", [Detection(track_id=2, bbox=(100, 50, 160, 250), conf=0.9)], None, 9520 + i * 0.2)
    friend = r.tracks[(1, 2)].gid
    assert friend != mine
    labels = []
    for i in range(6):
        d = Detection(track_id=3, bbox=(105, 52, 165, 252), conf=0.9)
        d.face_embedding = noisy(me)
        r.observe(1, "cam1", [d], None, 9522 + i * 0.2)
        labels.append(d.global_id)
    assert labels[0] == f"G{friend}" and labels[-1] == f"G{mine}"


def test_new_number_waits_for_evidence_and_a_returning_person_gets_the_old_one(monkeypatch):
    """User, 2026-12-22: better a number 3-4 s late than a new one. Someone coming back whose face matches only
    moderately at first still gets their old number, because the face is gathered before a new one is made."""
    monkeypatch.setattr(settings, "reid_assign_delay_s", 3.0)
    r = new_reid()
    me = person()
    for i in range(20):
        d = det(1, noisy(me))
        r.observe(1, "cam1", [d], None, 10000 + i * 0.2)
    mine = r.tracks[(1, 1)].gid
    assert d.global_id == f"G{mine}"
    # back after 30 s, much later than continuity; the first faces are poor (side view)
    labels = []
    for i in range(20):
        emb = blend(me, person(), 0.45) if i < 3 else noisy(me, 0.08)
        d = det(2, emb)
        r.observe(1, "cam1", [d], None, 10034 + i * 0.2)
        labels.append(d.global_id)
    assert labels[0] is None  # still checking
    assert all(l in (None, f"G{mine}") for l in labels), labels
    assert labels[-1] == f"G{mine}"


def test_enrol_from_a_number_refuses_mixed_faces():
    from app.api.identities import IDENTITY_ENROL_MIN
    from app.api.persons import consistency_problem
    a, b = person(), person()
    same = [noisy(a, 0.02) for _ in range(4)]
    assert consistency_problem(same, IDENTITY_ENROL_MIN) is None
    mixed = same + [blend(a, b, 0.25)]  # one sighting mostly of someone else (~0.3 to the rest)
    assert consistency_problem(mixed, IDENTITY_ENROL_MIN) is not None
