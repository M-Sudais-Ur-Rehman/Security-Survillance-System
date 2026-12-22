"""Person identification: every person the cameras see gets one persistent identity ("G12"),
consistent across cameras, across re-entries into the same camera and across days, plus a sightings
log (the person's journey). Operators can name an identity, enrol it for face recognition, merge
duplicates and split wrong links (app/api/identities.py). The registry is persisted to the
database by app/services/identities.py.

Cues used to link a new track to an existing identity, strongest first:
1. Enrolled identity (face recognition confirmed an enrolled person): same person_id means the
   same identity.
2. Face appearance of *unknown* people: the per-track mean ArcFace embedding. On public test clips
   ArcFace separates people cleanly (same person >= 0.48, different people <= 0.09), so a
   track-averaged similarity >= REID_FACE_THRESHOLD (0.45) with a margin over the runner-up is a
   reliable link. Faces are matched against every identity kept in memory (identity_retention_days).
3. Optional body appearance: if MODELS_DIR/reid.onnx exists (a person re-ID network such as OSNet
   exported to ONNX, input Nx3x256x128), body embeddings link people whose face is not visible,
   within REID_WINDOW_MINUTES only (clothes change between days). Generic ImageNet features and
   colour histograms were measured and rejected: they rate different people in one scene as more
   similar than one person over time.

Duplicate / inconsistency detection (each becomes an IdentityConflict for review plus an event):
* duplicate_id       two identities whose face signatures agree (the same person got two ids, e.g. the
                     face was hidden at first). Very strong agreement is merged automatically
                     (auto_merged); a weaker one is queued for the operator.
* identity_clash     two identities with the same enrolled person seen in the same frame (one of them
                     is a misidentification, a look-alike or a photo held up to the camera).
* simultaneous       one identity on two cameras at the same moment that are too far apart to overlap
                     (cloned badge photo, spoofing, or a wrong link).
* impossible_travel  seen on camera A and then camera B faster than a person can move between them.
* wearable_mismatch  a wearable assigned to one person is carried by someone the cameras recognise as
                     someone else (device swapped or borrowed). Checked in app/services/identities.py.
Two identities seen together in one frame are known to be different people and are never merged.

The registry is shared by all camera pipelines (thread-safe).
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import settings
from .types import DetectedEvent, Detection

log = logging.getLogger(__name__)
MIN_FACE_OBS = 2       # face observations a track needs before it is linked
MAX_TRACK_OBS = 8
MIN_BODY_OBS = 3
CONTINUITY_S = 3.0     # a track starting this soon after another ended nearby on the same camera is that person
CONTINUITY_LONG_S = 5.0  # ... or this soon, when that track is the only candidate and nobody else is near
CONTINUITY_FACE_MIN = 0.25  # a carried-over number is dropped when the new track's face is less alike than this
PROVISIONAL_AFTER = 5  # analysed frames without face/body evidence before an unnamed person gets a number anyway
TRACK_TTL = 10.0       # seconds a (camera, track) binding survives without a detection
SIMULTANEOUS_S = 2.0   # two cameras "at the same moment"
CONFLICT_COOLDOWN = 600.0
MAX_SIGHTINGS = 100
MAX_IDENTITIES = 20000


def _overlap(inner, outer) -> float:
    """Share of box `inner` that lies inside box `outer`."""
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / area


def _grow(b, f: float):
    w, h = b[2] - b[0], b[3] - b[1]
    return (b[0] - f * w, b[1] - f * h, b[2] + f * w, b[3] + f * h)


def _numberable(d: Detection) -> bool:
    """Worth a number without face or body evidence: the head is visible, or most of a body. An arm or an ear
    filling a close-up got its own short-lived number (6 of them in the 2026-12-22 replays)."""
    kp = d.keypoints
    if kp is None:
        return True
    vis = kp[:, 2] >= 0.5
    return bool(vis[0] or vis[1] or vis[2]) or int(vis.sum()) >= 6


def _whole_body(d: Detection) -> bool:
    """The body re-ID network compares 256x128 full-body pictures (clothes top to bottom). A head-and-shoulders
    crop gives it nothing to compare and produced short-lived extra numbers; such people wait for their face."""
    x1, y1, x2, y2 = d.bbox
    if (y2 - y1) < 1.6 * max(x2 - x1, 1.0):
        return False
    if d.keypoints is None:
        return True
    from .actions import full_body
    return full_body(d.keypoints)


def _norm(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(min(1.0, h)))


@dataclass
class Sighting:
    sid: int
    device_id: int
    device_name: str
    first: float
    last: float
    via: str = "new"
    face_sum: np.ndarray | None = None
    face_n: int = 0
    thumb: str | None = None
    dirty: bool = True

    @property
    def face_sig(self) -> np.ndarray | None:
        return None if self.face_sum is None or self.face_n == 0 else _norm(self.face_sum)

    def add_face(self, emb: np.ndarray) -> None:
        self.face_sum = emb.copy() if self.face_sum is None or self.face_sum.shape != emb.shape else self.face_sum + emb
        self.face_n += 1

    def to_dict(self) -> dict:
        return {"id": self.sid, "device_id": self.device_id, "device_name": self.device_name, "first": self.first,
                "last": self.last, "seconds": round(self.last - self.first, 1), "via": self.via,
                "has_face": self.face_n > 0, "thumb": bool(self.thumb)}


@dataclass
class GlobalIdentity:
    gid: int
    face_sig: np.ndarray | None = None
    body_sig: np.ndarray | None = None
    face_obs: int = 0
    person_id: int | None = None
    person_name: str | None = None
    name: str | None = None          # operator label
    notes: str = ""
    sightings: list[Sighting] = field(default_factory=list)
    first_seen: float = 0.0
    last_seen: float = 0.0
    body_seen: float = 0.0           # last time the body signature was refreshed
    active: set[tuple[int, int]] = field(default_factory=set)  # (device, track) currently bound
    devices: set[int] = field(default_factory=set)
    wearable_ids: set[int] = field(default_factory=set)
    distinct: set[int] = field(default_factory=set)  # ids known to be other people (seen together / operator)
    best_face_q: float = 0.0
    thumb: str | None = None
    status: str = "active"           # active | merged
    merged_into: int | None = None
    pending_via: str | None = None   # how the last track was linked; recorded on its next new sighting
    dirty: bool = True

    @property
    def label(self) -> str:
        return f"G{self.gid}"

    @property
    def display_name(self) -> str | None:
        return self.name or self.person_name

    def to_dict(self, sightings: int = 20) -> dict:
        return {"global_id": self.label, "id": self.gid, "name": self.name, "display_name": self.display_name,
                "person_id": self.person_id, "person_name": self.person_name, "notes": self.notes,
                "first_seen": self.first_seen, "last_seen": self.last_seen, "face_obs": self.face_obs,
                "has_face": self.face_sig is not None, "has_body": self.body_sig is not None,
                "devices": sorted(self.devices), "wearable_ids": sorted(self.wearable_ids),
                "status": self.status, "merged_into": self.merged_into, "thumb": bool(self.thumb),
                "active_on": sorted({dev for dev, _ in self.active}),
                "sighting_count": len(self.sightings),
                "sightings": [s.to_dict() for s in self.sightings[-sightings:]] if sightings else []}


@dataclass
class _Track:
    faces: list[np.ndarray] = field(default_factory=list)
    bodies: list[np.ndarray] = field(default_factory=list)
    gid: int | None = None
    last_seen: float = 0.0
    first_seen: float = 0.0
    n: int = 0                 # frames this track was observed
    last_box: tuple[float, float, float] | None = None  # (cx, cy, height) at last sighting, for continuity
    edge: str | None = None    # "left" / "right" when the box touches that side of the picture
    provisional: bool = False  # numbered before there was evidence to look for an earlier identity
    unverified: bool = False   # number carried over by position only (continuity): checked against the face first
    refused: set = field(default_factory=set)  # numbers this track's face showed it is not


class BodyEncoder:
    """Optional person re-ID network: links people whose face is not visible (back to the camera, far away).

    Two formats, the first found wins:
      * MODELS_DIR/reid.onnx: OSNet-style ONNX, NCHW 256x128 RGB, ImageNet normalisation (onnxruntime)
      * MODELS_DIR/reid/person-reidentification-retail-0288.xml (+ .bin): Intel Open Model Zoo, Apache-2.0,
        NCHW 256x128 BGR 0..255 without normalisation (OpenVINO, CPU). scripts/download_models.py --reid fetches it.
    """
    OMZ_NAME = "person-reidentification-retail-0288"

    def __init__(self) -> None:
        self.session = None
        self.kind = None
        onnx_path = settings.models_dir / "reid.onnx"
        ov_path = settings.models_dir / "reid" / f"{self.OMZ_NAME}.xml"
        try:
            if onnx_path.exists():
                import onnxruntime as ort

                from .face import onnx_providers
                self.session = ort.InferenceSession(str(onnx_path), providers=onnx_providers())
                self.input = self.session.get_inputs()[0].name
                self.kind = "onnx"
                log.info("Body re-ID model loaded: %s", onnx_path)
            elif ov_path.exists():
                import openvino as ov
                self.session = ov.Core().compile_model(str(ov_path), "CPU")
                self.kind = "openvino"
                log.info("Body re-ID model loaded (OpenVINO, CPU): %s", ov_path)
        except Exception:
            log.exception("could not load the body re-ID model")
            self.session = None

    def __call__(self, crops: list[np.ndarray]) -> list[np.ndarray]:
        if self.session is None or not crops:
            return []
        if self.kind == "openvino":
            out = []
            for c in crops:  # this model takes batch 1
                x = cv2.resize(c, (128, 256)).transpose(2, 0, 1)[None].astype(np.float32)
                out.append(_norm(np.asarray(self.session([x])[0]).reshape(-1)))
            return out
        mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
        batch = np.stack([((cv2.resize(c, (128, 256))[:, :, ::-1] / 255.0 - mean) / std).transpose(2, 0, 1)
                          for c in crops]).astype(np.float32)
        out = self.session.run(None, {self.input: batch})[0]
        return [_norm(o.reshape(-1)) for o in out]


class GlobalReID:
    def __init__(self, body: BodyEncoder | None = None) -> None:
        self.lock = threading.RLock()
        self.ids: dict[int, GlobalIdentity] = {}
        self.aliases: dict[int, int] = {}            # merged id -> surviving id
        self.tracks: dict[tuple[int, int], _Track] = {}
        self.next_gid = 1
        self.next_sid = 1
        self.body = body if body is not None else BodyEncoder()
        self.positions: dict[int, tuple[float, float]] = {}   # camera id -> (lat, lon), set by the service
        self.position_fn = None                                # optional callable(device_id) -> (lat, lon) | None
        self.conflicts: list[dict] = []                        # new conflicts, drained by the service
        self._conflict_seen: dict[tuple, float] = {}
        self.merged_out: list[GlobalIdentity] = []            # absorbed identities, for the service
        self.deleted: list[int] = []                           # ids removed by an operator, for the service
        self.thumbs_dir = None                                 # set by the service (Path); None = no thumbnails
        self._thumb_jobs: list[tuple[str, np.ndarray]] = []

    # ---------- helpers ----------
    def resolve(self, gid: int) -> int:
        seen = set()
        while gid in self.aliases and gid not in seen:
            seen.add(gid)
            gid = self.aliases[gid]
        return gid

    def get(self, gid: int) -> GlobalIdentity | None:
        return self.ids.get(self.resolve(gid))

    def _position(self, device_id: int) -> tuple[float, float] | None:
        if self.position_fn is not None:
            try:
                p = self.position_fn(device_id)
                if p:
                    return p
            except Exception:
                pass
        return self.positions.get(device_id)

    def _conflict(self, kind: str, now: float, key: tuple, severity: str = "medium", **kw) -> None:
        k = (kind,) + key
        if now - self._conflict_seen.get(k, -1e18) < CONFLICT_COOLDOWN:
            return
        self._conflict_seen[k] = now
        self.conflicts.append({"kind": kind, "ts": now, "severity": severity, **kw})

    def add_conflict(self, kind: str, key: tuple, severity: str = "medium", now: float | None = None, **kw) -> None:
        """For other modules (device clone detection, wearable mismatch)."""
        with self.lock:
            self._conflict(kind, now or time.time(), key, severity, **kw)

    def drain_conflicts(self) -> list[dict]:
        with self.lock:
            out, self.conflicts = self.conflicts, []
            return out

    # ---------- matching ----------
    def _best(self, sig: np.ndarray, attr: str, exclude: set[int], since: float = 0.0) -> tuple[int | None, float, float]:
        scores = []
        for g in self.ids.values():
            ref = getattr(g, attr)
            if ref is None or g.gid in exclude or ref.shape != sig.shape or g.status != "active" or g.last_seen < since:
                continue
            scores.append((float(ref @ sig), g.gid))
        if not scores:
            return None, 0.0, 0.0
        scores.sort(reverse=True)
        return scores[0][1], scores[0][0], scores[1][0] if len(scores) > 1 else 0.0

    def _new(self, now: float) -> GlobalIdentity:
        g = GlobalIdentity(self.next_gid, first_seen=now, last_seen=now)
        self.ids[g.gid] = g
        self.next_gid += 1
        return g

    def observe(self, device_id: int, device_name: str, dets: list[Detection], img: np.ndarray | None,
                now: float | None = None) -> list[DetectedEvent]:
        """Called once per analysed frame. Sets d.global_id and returns 'seen_again' events."""
        now = now or time.time()
        events: list[DetectedEvent] = []
        body_crops: list[tuple[Detection, np.ndarray]] = []
        dets = self._fold_faces_into_bodies(dets)
        with self.lock:
            for d in dets:
                key = (device_id, d.track_id)
                t = self.tracks.setdefault(key, _Track())
                if t.n == 0:
                    t.first_seen = now
                t.last_seen = now
                t.n += 1
                x1, y1, x2, y2 = d.bbox
                t.last_box = ((x1 + x2) / 2, (y1 + y2) / 2, max(y2 - y1, 1.0))
                fw = img.shape[1] if img is not None else None
                t.edge = "left" if x1 <= 2 else "right" if fw is not None and x2 >= fw - 3 else None
                emb = getattr(d, "face_embedding", None)
                if emb is not None:
                    t.faces = (t.faces + [emb])[-MAX_TRACK_OBS:]
                if (self.body.session is not None and img is not None and d.source == "body" and d.conf >= 0.5
                        and d.height >= 96 and _whole_body(d) and (t.gid is None or len(t.bodies) < MAX_TRACK_OBS)):
                    x1, y1, x2, y2 = map(int, d.bbox)
                    crop = img[max(0, y1):y2, max(0, x1):x2]
                    if crop.size:
                        body_crops.append((d, crop))
        bodies = self.body([c for _, c in body_crops]) if body_crops else []
        with self.lock:
            for (d, _), b in zip(body_crops, bodies):
                t = self.tracks[(device_id, d.track_id)]
                t.bodies = (t.bodies + [b])[-MAX_TRACK_OBS:]
            frame_gids: list[int] = []
            frame_boxes: dict[int, tuple] = {}
            for d in dets:
                key = (device_id, d.track_id)
                t = self.tracks[key]
                if t.gid is not None:
                    t.gid = self.resolve(t.gid)
                    if t.gid not in self.ids:
                        t.gid = None
                if t.gid is not None and t.unverified:
                    self._verify_continuity(key, t, d.person_id, now)
                if t.gid is not None and t.provisional and (len(t.faces) >= MIN_FACE_OBS or len(t.bodies) >= MIN_BODY_OBS):
                    self._relink(key, t, device_id, now)
                if t.gid is None:
                    ev = self._assign(key, t, d, device_id, now)
                    if ev:
                        events.append(ev)
                g = self.ids.get(t.gid) if t.gid else None
                if g is None:
                    continue
                g.active.add(key)
                self._update_identity(g, t, d, device_id, device_name, img, now)
                d.global_id = g.label
                if g.name and not d.person_name:
                    d.identity_name = g.name
                frame_gids.append(g.gid)
                if d.source != "face":
                    frame_boxes[g.gid] = d.bbox
            self._co_seen(frame_gids, now, frame_boxes)
            for gid in set(frame_gids):
                self._check_simultaneous(self.ids[gid], now)
            self._expire(now)
            jobs, self._thumb_jobs = self._thumb_jobs, []
        for path, crop in jobs:
            try:
                cv2.imwrite(path, crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            except Exception:
                log.exception("could not write %s", path)
        return events

    @staticmethod
    def _fold_faces_into_bodies(dets: list[Detection]) -> list[Detection]:
        """A face-only detection that overlaps a body box is that person's own face, not a second person.

        Close to a phone, the face detector and YOLO sometimes both report the same person (face-only track +
        head-and-shoulders body track). Counted as two people "seen together", they got two numbers that could
        never be merged (live test 2026-12-17: G1 and G11 for one person). The face's embedding goes to the
        body track instead, and the face-only detection is left out of numbering."""
        bodies = [d for d in dets if d.source != "face"]
        out = []
        for d in dets:
            if d.source == "face" and bodies:
                fb = d.face_bbox or d.bbox
                owner = max(bodies, key=lambda b: _overlap(fb, _grow(b.bbox, 0.2)))
                if _overlap(fb, _grow(owner.bbox, 0.2)) >= 0.5:
                    if getattr(owner, "face_embedding", None) is None and d.face_embedding is not None:
                        owner.face_embedding = d.face_embedding
                    if owner.person_id is None and d.person_id is not None:
                        owner.person_id, owner.person_name = d.person_id, d.person_name
                    continue
            out.append(d)
        return out

    def _busy(self, key, device_id: int, now: float) -> set[int]:
        """Ids bound to another live track on the same camera: they cannot be this person."""
        return {g.gid for g in self.ids.values() for (dev, tr) in g.active
                if dev == device_id and tr != key[1] and self.tracks.get((dev, tr), _Track()).last_seen > now - 2}

    def _continuity(self, key, t: _Track, busy: set[int], now: float, person_id: int | None = None) -> int | None:
        """The tracker often splits one person into several tracks (turning round, motion blur, a moment
        hidden behind something): 14 tracks for one person in 4 minutes on the 2026-12-17 test. A new track
        that starts within CONTINUITY_S of another track on the same camera ending, close to where it ended,
        is that person: keep the number."""
        if t.last_box is None:
            return None
        cx, cy, h = t.last_box
        cands = []
        for (dev, tr), o in self.tracks.items():
            if dev != key[0] or tr == key[1] or o.gid is None or o.last_box is None:
                continue
            gap = now - o.last_seen
            if not (0.15 < gap <= CONTINUITY_LONG_S):
                continue
            gid = self.resolve(o.gid)
            if gid not in self.ids or gid in t.refused or self._held_now(gid, key, now):
                continue
            g = self.ids[gid]
            if person_id is not None and g.person_id is not None and g.person_id != person_id:
                continue  # the face already says this is another enrolled person
            ox, oy, oh = o.last_box
            if t.edge is not None and o.edge != t.edge:
                continue  # walking in at the side of the picture is a new arrival, not the person who left mid-frame
            if not 0.6 <= h / max(oh, 1.0) <= 1.6:
                continue  # an arm or ear close-up is not the whole person who just left (2026-12-22 replays)
            if self._someone_near(key, (ox, oy, oh), now):
                continue  # another person is right there: the new track may well be them
            dist = math.hypot(cx - ox, cy - oy) / max(oh, h)
            if dist <= 0.75 + 0.5 * min(gap, CONTINUITY_S):
                cands.append((dist, gap, gid))
        if not cands:
            return None
        dist, gap, gid = min(cands)
        if gap > CONTINUITY_S and len({c[2] for c in cands}) > 1:
            return None  # a longer gap is only bridged when nobody else could be the one coming back
        return gid

    def _someone_near(self, key, box, now: float) -> bool:
        """Another track in view right now within one body height of where a track ended."""
        ox, oy, oh = box
        for k, o in self.tracks.items():
            if k == key or k[0] != key[0] or o.last_box is None or o.last_seen < now - 0.15:
                continue
            x, y, h = o.last_box
            if math.hypot(x - ox, y - oy) < max(h, oh):
                return True
        return False

    def _verify_continuity(self, key, t: _Track, person_id: int | None = None, now: float = 0.0) -> None:
        """A number carried over by position alone can be wrong: on 2026-12-22 one person stood up and a friend sat
        down where they had been, and the friend got their number. Once the new track shows a face, compare it with
        the identity's face; a clear mismatch drops the number (the track is then matched afresh)."""
        g = self.ids.get(t.gid)
        if g is None:
            t.unverified = False
            return
        if person_id is not None and g.person_id is not None and person_id != g.person_id:
            log.info("reid %s/%s: dropped %s (continuity, enrolled as someone else)", key[0], key[1], g.label)
            g.active.discard(key)
            t.refused.add(g.gid)
            t.gid, t.unverified = None, False
            return
        if len(t.faces) >= MIN_FACE_OBS and g.face_sig is None:
            # nothing to compare with (the number was given before any face showed): if the face matches another
            # number, this track is that person; switch to it (the two numbers stay separate)
            match, score, via, _ = self._match(t, self._busy(key, key[0], now) | {g.gid}, now, key[0])
            if match is not None and via == "face":
                log.info("reid %s/%s: %s -> %s (continuity corrected by face %.2f)", key[0], key[1], g.label,
                         self.ids[match].label, score)
                g.active.discard(key)
                t.refused.add(g.gid)
                t.gid = match
                self.ids[match].active.add(key)
            t.unverified = False
            return
        if len(t.faces) >= MIN_FACE_OBS:
            sig = _norm(np.mean(t.faces, axis=0))
            if g.face_sig is not None and g.face_sig.shape == sig.shape and float(g.face_sig @ sig) < CONTINUITY_FACE_MIN:
                log.info("reid %s/%s: dropped %s (continuity, face %.2f)", key[0], key[1], g.label, float(g.face_sig @ sig))
                g.active.discard(key)
                t.refused.add(g.gid)
                t.gid = None
            t.unverified = False
        elif t.n > PROVISIONAL_AFTER * 6:
            t.unverified = False  # no face ever showed: keep the number

    def _held_now(self, gid: int, key, now: float) -> bool:
        """Another track that is in view right now carries this number."""
        return any(self.tracks.get(k, _Track()).last_seen >= now - 0.15 for k in self.ids[gid].active if k != key)

    def _match(self, t: _Track, busy: set[int], now: float, device_id: int | None = None) -> tuple[int | None, float, str | None, dict]:
        """Best earlier identity for this track from all its evidence: (gid, score, via, scores for the log).

        Face first. If the face does not match anyone (a far-away or side-on face gives a weak embedding), the
        body still can, unless that identity's face clearly belongs to someone else. Previously a face that
        matched nobody made a new number at once, so a person coming back at a distance always got a new one."""
        info: dict = {}
        face_sig = _norm(np.mean(t.faces, axis=0)) if len(t.faces) >= MIN_FACE_OBS else None
        if face_sig is not None:
            best, s1, s2 = self._best(face_sig, "face_sig", busy)
            info.update(face=round(s1, 3), face2=round(s2, 3), face_gid=best)
            if best is not None and s1 >= settings.reid_face_threshold and s1 - s2 >= 0.08:
                return best, s1, "face", info
        if len(t.bodies) >= MIN_BODY_OBS:
            body_sig = _norm(np.mean(t.bodies, axis=0))
            best, s1, s2 = self._best(body_sig, "body_sig", busy, since=now - settings.reid_window_minutes * 60)
            info.update(body=round(s1, 3), body2=round(s2, 3), body_gid=best)
            if best is not None and s1 >= settings.reid_body_threshold and s1 - s2 >= 0.05:
                g = self.ids[best]
                contradicts = (face_sig is not None and g.face_sig is not None and g.face_sig.shape == face_sig.shape
                               and float(g.face_sig @ face_sig) < settings.reid_face_reject)
                if not contradicts:
                    return best, s1, "body", info
                info["body_rejected_by_face"] = True
            # someone who left this camera in the last minute and comes back: a weaker body match is enough.
            # On real phone video the same person scored 0.48 median between tracks (0.70 almost never links).
            if device_id is not None:
                recent = {g.gid for g in self.ids.values() if g.status == "active" and device_id in g.devices
                          and now - g.last_seen <= settings.reid_recent_seconds}
                rb, r1, r2 = self._best(body_sig, "body_sig", busy | (set(self.ids) - recent))
                info.update(recent_body=round(r1, 3), recent_body2=round(r2, 3))
                if rb is not None and r1 >= settings.reid_body_recent_threshold and r1 - r2 >= 0.08:
                    g = self.ids[rb]
                    if not (face_sig is not None and g.face_sig is not None and g.face_sig.shape == face_sig.shape
                            and float(g.face_sig @ face_sig) < settings.reid_face_reject):
                        return rb, r1, "body_recent", info
        return None, 0.0, None, info

    def _loose_match(self, t: _Track, busy: set[int], now: float, device_id: int, info: dict):
        """After the waiting time, before making a new number: accept a somewhat weaker match to someone seen on
        this camera in the last minutes, when it clearly stands out from the next best and the face doesn't say
        otherwise."""
        recent = {g.gid for g in self.ids.values() if g.status == "active" and device_id in g.devices
                  and now - g.last_seen <= settings.reid_recent_seconds * 5}
        excl = busy | (set(self.ids) - recent)
        face_sig = _norm(np.mean(t.faces, axis=0)) if len(t.faces) >= MIN_FACE_OBS else None
        if face_sig is not None:
            best, s1, s2 = self._best(face_sig, "face_sig", excl)
            if best is not None and s1 >= settings.reid_face_threshold - 0.08 and s1 - s2 >= 0.1:
                info["loose_face"] = round(s1, 3)
                return best, s1, "face_loose"
        if len(t.bodies) >= MIN_BODY_OBS:
            body_sig = _norm(np.mean(t.bodies, axis=0))
            best, s1, s2 = self._best(body_sig, "body_sig", excl)
            if best is not None and s1 >= settings.reid_body_recent_threshold - 0.07 and s1 - s2 >= 0.1:
                g = self.ids[best]
                if not (face_sig is not None and g.face_sig is not None and g.face_sig.shape == face_sig.shape
                        and float(g.face_sig @ face_sig) < settings.reid_face_reject):
                    info["loose_body"] = round(s1, 3)
                    return best, s1, "body_loose"
        return None, 0.0, None

    def _relink(self, key, t: _Track, device_id: int, now: float) -> None:
        """A provisional number got its first real evidence (face or body): if it matches someone seen before,
        this is that person coming back, so the fresh number is folded into the earlier one."""
        own = self.ids.get(t.gid) if t.gid else None
        if own is None:
            t.provisional = False
            return
        busy = self._busy(key, device_id, now) | {own.gid}
        match, score, via, info = self._match(t, busy, now, key[0])
        # keep trying while evidence grows (a body match may come after a weak face), for a few seconds
        if match is None:
            # a face is the strongest evidence: keep looking until it has shown (people turn to the camera late)
            if (len(t.faces) >= MIN_FACE_OBS and t.n > PROVISIONAL_AFTER * 6) or t.n > PROVISIONAL_AFTER * 30:
                t.provisional = False
                log.info("reid %s/%s: kept %s (no earlier match) %s", key[0], key[1], own.label, info)
            return
        t.provisional = False
        keep = self.ids[match]
        if match in own.distinct or (own.person_id is not None and keep.person_id not in (None, own.person_id)):
            return  # never fold two different enrolled people together
        if own.person_id is not None and keep.person_id is None:
            keep.person_id, keep.person_name = own.person_id, own.person_name
        log.info("reid %s/%s: %s is %s again (via %s %.2f) %s", key[0], key[1], own.label, keep.label, via, score, info)
        self._merge(keep, own, now)
        t.gid = keep.gid

    def _assign(self, key, t: _Track, d: Detection, device_id: int, now: float) -> DetectedEvent | None:
        busy = self._busy(key, device_id, now) | t.refused
        gid, score, via = None, 0.0, None
        if d.person_id is not None:  # enrolled identity: strongest cue
            cands = [g for g in self.ids.values() if g.person_id == d.person_id and g.gid not in busy and g.status == "active"]
            if cands:
                gid, via = max(cands, key=lambda g: g.last_seen).gid, "identity"
        info: dict = {}
        if gid is None:
            cont = self._continuity(key, t, busy, now, d.person_id)
            if cont is not None:
                gid, via = cont, "continuity"
        # A new number only after the track has had a few seconds to show its face or body: the number appears a
        # little later, but someone coming back is matched to their old number instead of getting a fresh one
        # (user, 2026-12-22: "it can be 3-4 s late").
        # Enough evidence (several faces or body crops) ends the wait early.
        waiting = (d.person_id is None and now - t.first_seen < settings.reid_assign_delay_s
                   and len(t.faces) < MIN_FACE_OBS + 1 and len(t.bodies) < MIN_BODY_OBS + 2)
        if gid is None and (len(t.faces) >= MIN_FACE_OBS or len(t.bodies) >= MIN_BODY_OBS):
            gid, score, via, info = self._match(t, busy, now, device_id)
            if gid is None and not waiting and d.person_id is None:
                gid, score, via = self._loose_match(t, busy, now, device_id, info)
            if gid is None and not waiting and d.person_id is None:
                gid, via = self._new(now).gid, "new"
                # still allow a later, stronger match (more face or body samples) to fold it into an earlier id
                t.provisional = True
        if gid is None and d.person_id is not None:
            gid, via = self._new(now).gid, "new"
        if gid is None and not waiting and t.n >= PROVISIONAL_AFTER and len(t.faces) < MIN_FACE_OBS \
                and len(t.bodies) < MIN_BODY_OBS and _numberable(d):
            # no face or body evidence yet (back to the camera, no body re-ID model, small in the frame): give the
            # person a number now so every unnamed person on screen is numbered; _relink folds it into an earlier
            # identity if evidence turns up later.
            gid, via = self._new(now).gid, "new"
            t.provisional = True
        if gid is None:
            return None
        log.info("reid %s/%s: -> %s via %s %s", key[0], key[1], self.ids[gid].label, via, info)
        t.gid = gid
        t.unverified = via == "continuity"
        g = self.ids[gid]
        g.dirty = True
        g.pending_via = via
        if via != "new" and g.sightings:
            prev = g.sightings[-1]
            self._check_travel(g, prev, device_id, now)
            return DetectedEvent("reid", "seen_again", round(score, 3) if score else 1.0, d.track_id, d.person_id, {
                "global_id": g.label, "via": via, "from_device": prev.device_id, "from_name": prev.device_name,
                "gap_seconds": round(now - prev.last, 1), "same_camera": prev.device_id == device_id,
                "name": g.display_name})
        return None

    def _update_identity(self, g: GlobalIdentity, t: _Track, d: Detection, device_id: int, device_name: str,
                         img: np.ndarray | None, now: float) -> None:
        emb = getattr(d, "face_embedding", None)
        if t.unverified:
            emb = None  # not yet sure this is the same person: don't let their face or body reshape the identity
        if t.faces and emb is not None:
            sig = _norm(np.mean(t.faces, axis=0))
            g.face_sig = sig if g.face_sig is None or g.face_sig.shape != sig.shape else _norm(0.8 * g.face_sig + 0.2 * sig)
            g.face_obs += 1
            g.dirty = True
        if t.bodies and not t.unverified and (now - g.body_seen > 1.0 or g.body_sig is None):
            sig = _norm(np.mean(t.bodies, axis=0))
            g.body_sig = sig if g.body_sig is None or g.body_sig.shape != sig.shape else _norm(0.8 * g.body_sig + 0.2 * sig)
            g.body_seen = now
        if d.person_id is not None and not t.unverified and (g.person_id != d.person_id or g.person_name != d.person_name):
            g.person_id, g.person_name, g.dirty = d.person_id, d.person_name, True
        if d.wearable_id is not None and d.wearable_id not in g.wearable_ids:
            g.wearable_ids.add(d.wearable_id)
            g.dirty = True
        if device_id not in g.devices:
            g.devices.add(device_id)
            g.dirty = True
        s = g.sightings[-1] if g.sightings else None
        if s is None or s.device_id != device_id or now - s.last >= 10:
            s = Sighting(self.next_sid, device_id, device_name, now, now, via=g.pending_via or "new")
            self.next_sid += 1
            g.pending_via = None
            g.sightings.append(s)
            g.sightings = g.sightings[-MAX_SIGHTINGS:]
            if self.thumbs_dir is not None and img is not None:
                crop = self._crop(img, d.bbox, 0.05)
                if crop is not None:
                    s.thumb = str(self.thumbs_dir / f"s{s.sid}.jpg")
                    self._thumb_jobs.append((s.thumb, crop))
        s.last = now
        s.dirty = True
        if emb is not None:
            s.add_face(emb)
        q = d.face_quality or 0.0
        if self.thumbs_dir is not None and img is not None and d.face_bbox is not None and emb is not None and q > g.best_face_q + 0.05:
            crop = self._crop(img, d.face_bbox, 0.6)
            if crop is not None:
                g.best_face_q = q
                g.thumb = str(self.thumbs_dir / f"G{g.gid}.jpg")
                self._thumb_jobs.append((g.thumb, crop))
        g.last_seen = now
        if g.first_seen == 0:
            g.first_seen = now

    @staticmethod
    def _crop(img: np.ndarray, box, pad: float) -> np.ndarray | None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        x1, y1 = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh))
        x2, y2 = int(min(w, x2 + pad * bw)), int(min(h, y2 + pad * bh))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = img[y1:y2, x1:x2]
        scale = 256 / max(crop.shape[:2])
        return cv2.resize(crop, None, fx=scale, fy=scale) if scale < 1 else crop.copy()

    # ---------- duplicate / inconsistency checks (live) ----------
    def _co_seen(self, gids: list[int], now: float, boxes: dict | None = None) -> None:
        """Identities visible in one frame are different people. Two of them with the same enrolled
        person is an identity clash. Except two boxes on top of each other: the tracker sometimes reports one
        person twice (2026-12-22 replay), and marking those 'different people' kept them apart for good."""
        uniq = sorted(set(gids))
        boxes = boxes or {}
        for i, a in enumerate(uniq):
            for b in uniq[i + 1:]:
                ba, bb = boxes.get(a), boxes.get(b)
                if ba is not None and bb is not None and max(_overlap(ba, bb), _overlap(bb, ba)) >= 0.7:
                    continue
                ga, gb = self.ids[a], self.ids[b]
                if b not in ga.distinct:
                    ga.distinct.add(b)
                    gb.distinct.add(a)
                    ga.dirty = gb.dirty = True
                if ga.person_id is not None and ga.person_id == gb.person_id:
                    dev = next((dv for dv, _ in ga.active), None)
                    self._conflict("identity_clash", now, (a, b), "high", identity_a=a, identity_b=b,
                                   person_a=ga.person_id, person_b=gb.person_id, device_a=dev, device_b=dev,
                                   data={"person_name": ga.person_name,
                                         "reason": "the same enrolled person was recognised twice in one frame"})

    def _check_simultaneous(self, g: GlobalIdentity, now: float) -> None:
        devs = sorted({dev for dev, tr in g.active
                       if now - self.tracks.get((dev, tr), _Track()).last_seen <= SIMULTANEOUS_S})
        if len(devs) < 2 or (g.person_id is None and g.face_sig is None):
            return  # only identities backed by a face / enrolment: a body-only link is too weak to accuse
        for i, a in enumerate(devs):
            for b in devs[i + 1:]:
                pa, pb = self._position(a), self._position(b)
                if pa and pb:
                    dist = haversine_m(pa, pb)
                    if dist <= settings.identity_overlap_m:
                        continue
                    sev, data = "high", {"distance_m": round(dist)}
                elif settings.identity_flag_unknown_positions:
                    sev, data = "low", {"distance_m": None, "reason": "camera positions unknown"}
                else:
                    continue
                data.update(name=g.display_name, global_id=g.label)
                self._conflict("simultaneous", now, (g.gid, a, b), sev, identity_a=g.gid, person_a=g.person_id,
                               device_a=a, device_b=b, data=data)

    def _check_travel(self, g: GlobalIdentity, prev: Sighting, device_id: int, now: float) -> None:
        if prev.device_id == device_id:
            return
        pa, pb = self._position(prev.device_id), self._position(device_id)
        if not (pa and pb):
            return
        dist = haversine_m(pa, pb)
        gap = max(now - prev.last, 0.0)
        if dist <= settings.identity_overlap_m or gap <= SIMULTANEOUS_S:
            return  # overlapping cameras / simultaneous (handled by _check_simultaneous)
        speed = dist / max(gap, 0.1)
        if speed > settings.identity_max_speed_mps:
            self._conflict("impossible_travel", now, (g.gid, prev.device_id, device_id), "high", identity_a=g.gid,
                           person_a=g.person_id, device_a=prev.device_id, device_b=device_id, score=round(speed, 1),
                           data={"distance_m": round(dist), "gap_seconds": round(gap, 1), "speed_mps": round(speed, 1),
                                 "name": g.display_name, "global_id": g.label})

    # ---------- duplicate scan (periodic) ----------
    def scan_duplicates(self, now: float | None = None) -> list[dict]:
        """Find identities that are probably the same person. Merges the certain ones, queues the rest.
        Returns the actions taken (also queued as conflicts)."""
        now = now or time.time()
        actions = []
        with self.lock:
            live = [g for g in self.ids.values() if g.status == "active"]
            # 1) the same enrolled person under two ids (never seen together) -> merge
            by_person: dict[int, list[GlobalIdentity]] = {}
            for g in live:
                if g.person_id is not None:
                    by_person.setdefault(g.person_id, []).append(g)
            for group in by_person.values():
                group.sort(key=lambda g: g.first_seen or g.last_seen)
                keep = group[0]
                for other in group[1:]:
                    if other.gid in keep.distinct or keep.status != "active" or other.status != "active":
                        continue
                    self._merge(keep, other, now)
                    actions.append(("auto_merged", keep.gid, other.gid, 1.0, "same enrolled person"))
            # 2) face signatures that agree
            live = [g for g in self.ids.values() if g.status == "active" and g.face_sig is not None]
            if len(live) >= 2:
                dims = {}
                for g in live:
                    dims.setdefault(g.face_sig.shape[0], []).append(g)
                for group in dims.values():
                    m = np.stack([g.face_sig for g in group])
                    sim = m @ m.T
                    np.fill_diagonal(sim, -1)
                    pairs = np.argwhere(np.triu(sim >= settings.identity_duplicate_threshold, 1))
                    for i, j in sorted(pairs.tolist(), key=lambda p: -sim[p[0], p[1]]):
                        a, b = group[i], group[j]
                        if a.status != "active" or b.status != "active" or b.gid in a.distinct:
                            continue
                        if a.person_id is not None and b.person_id is not None and a.person_id != b.person_id:
                            continue  # face recognition already says they are different enrolled people
                        s = float(sim[i, j])
                        keep, other = (a, b) if (a.first_seen or a.last_seen) <= (b.first_seen or b.last_seen) else (b, a)
                        if s >= settings.identity_automerge_threshold:
                            self._merge(keep, other, now)
                            actions.append(("auto_merged", keep.gid, other.gid, s, "face signatures agree"))
                        else:
                            self._conflict("duplicate_id", now, (keep.gid, other.gid), "medium", identity_a=keep.gid,
                                           identity_b=other.gid, person_a=keep.person_id, person_b=other.person_id,
                                           score=round(s, 3), data={"reason": "face signatures are similar"})
            for kind, keep, other, s, why in actions:
                self._conflict(kind, now, (keep, other), "low", identity_a=keep, identity_b=other, score=round(s, 3),
                               status="merged", data={"reason": why})
        return [{"kind": k, "keep": a, "absorbed": b, "score": s} for k, a, b, s, _ in actions]

    # ---------- operator tools ----------
    def _merge(self, keep: GlobalIdentity, other: GlobalIdentity, now: float) -> None:
        n1, n2 = max(keep.face_obs, 1), max(other.face_obs, 1)
        if other.face_sig is not None:
            if keep.face_sig is None or keep.face_sig.shape != other.face_sig.shape:
                keep.face_sig = other.face_sig if keep.face_sig is None else keep.face_sig
            else:
                keep.face_sig = _norm(n1 * keep.face_sig + n2 * other.face_sig)
        if other.body_sig is not None and keep.body_sig is None:
            keep.body_sig = other.body_sig
        keep.face_obs += other.face_obs
        keep.person_id = keep.person_id if keep.person_id is not None else other.person_id
        keep.person_name = keep.person_name or other.person_name
        keep.name = keep.name or other.name
        if other.notes and other.notes not in keep.notes:
            keep.notes = (keep.notes + "\n" + other.notes).strip()
        for s in other.sightings:
            s.dirty = True
        keep.sightings = sorted(keep.sightings + other.sightings, key=lambda s: s.first)[-MAX_SIGHTINGS:]
        keep.first_seen = min(x for x in (keep.first_seen, other.first_seen) if x) if (keep.first_seen or other.first_seen) else now
        keep.last_seen = max(keep.last_seen, other.last_seen)
        keep.devices |= other.devices
        keep.wearable_ids |= other.wearable_ids
        keep.distinct = (keep.distinct | other.distinct) - {keep.gid, other.gid}
        for gid in keep.distinct:
            peer = self.ids.get(gid)
            if peer:
                peer.distinct.discard(other.gid)
                peer.distinct.add(keep.gid)
        if other.best_face_q > keep.best_face_q:
            keep.best_face_q, keep.thumb = other.best_face_q, other.thumb
        for key in other.active:
            t = self.tracks.get(key)
            if t:
                t.gid = keep.gid
        keep.active |= other.active
        other.active = set()
        other.status, other.merged_into, other.dirty = "merged", keep.gid, True
        keep.dirty = True
        self.aliases[other.gid] = keep.gid
        del self.ids[other.gid]
        self.merged_out.append(other)
        log.info("identity %s merged into %s", other.label, keep.label)

    def merge(self, keep_gid: int, other_gid: int, now: float | None = None) -> GlobalIdentity:
        with self.lock:
            keep, other = self.get(keep_gid), self.get(other_gid)
            if keep is None or other is None:
                raise KeyError("unknown identity")
            if keep.gid == other.gid:
                return keep
            keep.distinct.discard(other.gid)
            other.distinct.discard(keep.gid)
            self._merge(keep, other, now or time.time())
            return keep

    def split(self, gid: int, sighting_ids: list[int], now: float | None = None) -> GlobalIdentity:
        """Move the given sightings to a new identity (an operator says they are someone else). The two
        identities are marked distinct so they are not linked or merged again."""
        now = now or time.time()
        with self.lock:
            g = self.get(gid)
            if g is None:
                raise KeyError("unknown identity")
            move = [s for s in g.sightings if s.sid in set(sighting_ids)]
            stay = [s for s in g.sightings if s.sid not in set(sighting_ids)]
            if not move or not stay:
                raise ValueError("choose some, but not all, of the identity's sightings")
            new = self._new(now)
            new.sightings, g.sightings = move, stay
            for s in move:
                s.dirty = True
            for x in (g, new):
                sigs = [s.face_sig for s in x.sightings if s.face_sig is not None]
                x.face_sig = _norm(np.mean(sigs, axis=0)) if sigs else None
                x.face_obs = sum(s.face_n for s in x.sightings)
                x.first_seen = min(s.first for s in x.sightings)
                x.last_seen = max(s.last for s in x.sightings)
                x.devices = {s.device_id for s in x.sightings}
                x.dirty = True
            new.body_sig = None
            if g.person_id is not None and g.face_sig is None and new.face_sig is not None:
                pass  # keep enrolment on the original
            g.distinct.add(new.gid)
            new.distinct.add(g.gid)
            # live tracks on cameras whose current sighting moved follow the moved sightings
            moved_now = {s.device_id for s in move if now - s.last < TRACK_TTL}
            for key in list(g.active):
                if key[0] in moved_now and not any(s.device_id == key[0] and now - s.last < TRACK_TTL for s in stay):
                    g.active.discard(key)
                    new.active.add(key)
                    if key in self.tracks:
                        self.tracks[key].gid = new.gid
            return new

    def mark_distinct(self, a: int, b: int) -> None:
        with self.lock:
            ga, gb = self.get(a), self.get(b)
            if ga is None or gb is None:
                raise KeyError("unknown identity")
            ga.distinct.add(gb.gid)
            gb.distinct.add(ga.gid)
            ga.dirty = gb.dirty = True

    def update(self, gid: int, **fields) -> GlobalIdentity:
        with self.lock:
            g = self.get(gid)
            if g is None:
                raise KeyError("unknown identity")
            for k, v in fields.items():
                if k in ("name", "notes", "person_id", "person_name"):
                    setattr(g, k, v)
            g.dirty = True
            return g

    def delete(self, gid: int) -> None:
        """Forget an identity (privacy / data-subject request): its face signature is dropped too."""
        with self.lock:
            g = self.get(gid)
            if g is None:
                raise KeyError("unknown identity")
            for key in g.active:
                t = self.tracks.get(key)
                if t:
                    t.gid, t.faces, t.bodies = None, [], []
            for peer in self.ids.values():
                peer.distinct.discard(g.gid)
            del self.ids[g.gid]
            self.deleted.append(g.gid)

    # ---------- housekeeping ----------
    def _expire(self, now: float) -> None:
        for key in [k for k, t in self.tracks.items() if now - t.last_seen > TRACK_TTL]:
            t = self.tracks.pop(key)
            g = self.ids.get(t.gid) if t.gid else None
            if g:
                g.active.discard(key)
        if len(self.ids) > 64 and (now - getattr(self, "_last_evict", 0)) > 30:
            self._last_evict = now
            self._evict(now)
        elif not settings.identity_retention_days:
            self._evict(now)

    def _evict(self, now: float) -> None:
        """Identities without a face can only be re-found by body (REID_WINDOW_MINUTES); identities with a
        face are kept for identity_retention_days. Evicted ids stay in the database."""
        body_window = settings.reid_window_minutes * 60
        keep_window = settings.identity_retention_days * 86400
        drop = []
        for gid, g in self.ids.items():
            if g.active or g.dirty:
                continue
            age = now - g.last_seen
            if (g.face_sig is None and g.person_id is None and age > body_window) or age > keep_window:
                drop.append(gid)
        if len(self.ids) - len(drop) > MAX_IDENTITIES:
            rest = sorted((g for g in self.ids.values() if g.gid not in drop and not g.active and not g.dirty),
                          key=lambda g: g.last_seen)
            drop += [g.gid for g in rest[:len(self.ids) - len(drop) - MAX_IDENTITIES]]
        for gid in drop:
            del self.ids[gid]

    def recent(self, minutes: float = 30) -> list[dict]:
        cutoff = time.time() - minutes * 60
        with self.lock:
            return [g.to_dict() for g in sorted(self.ids.values(), key=lambda g: -g.last_seen) if g.last_seen >= cutoff]

    def snapshot(self) -> list[dict]:
        with self.lock:
            return [g.to_dict(sightings=0) for g in self.ids.values()]


_instance: GlobalReID | None = None
_instance_lock = threading.Lock()


def get_reid() -> GlobalReID:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = GlobalReID()
    return _instance
