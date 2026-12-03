"""Cross-camera person re-identification: one global ID ("G12") per person across all cameras
and across re-entries into the same camera, plus a sightings log (where and when the person was
seen). This is the "person journey" / "search across cameras" feature of commercial VMS.

Cues, strongest first:
1. Enrolled identity (face recognition confirmed a watch-list person): same person_id means the same
   global ID.
2. Face appearance of *unknown* people: the per-track mean ArcFace embedding. On public test clips
   ArcFace separates people cleanly (same person >= 0.48, different people <= 0.09), so a
   track-averaged similarity >= REID_FACE_THRESHOLD (0.45) with a margin over the runner-up is a
   reliable link.
3. Optional body appearance: if MODELS_DIR/reid.onnx exists (a person re-ID network such as OSNet
   or LMBN exported to ONNX, input 1x3x256x128), body embeddings link people whose face is not
   visible. Not shipped by default. We measured generic ImageNet features and colour histograms on
   the same clips: they rate different people in the same scene as more similar than the same
   person over time, so they are deliberately NOT used.

The registry is shared by all camera pipelines (thread-safe). IDs live for REID_WINDOW_MINUTES
after the last sighting.
"""
from __future__ import annotations

import logging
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


def _norm(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


@dataclass
class Sighting:
    device_id: int
    device_name: str
    first: float
    last: float

    def to_dict(self) -> dict:
        return {"device_id": self.device_id, "device_name": self.device_name, "first": self.first, "last": self.last,
                "seconds": round(self.last - self.first, 1)}


@dataclass
class GlobalIdentity:
    gid: int
    face_sig: np.ndarray | None = None
    body_sig: np.ndarray | None = None
    person_id: int | None = None
    person_name: str | None = None
    sightings: list[Sighting] = field(default_factory=list)
    last_seen: float = 0.0
    active: set[tuple[int, int]] = field(default_factory=set)  # (device, track) currently bound

    @property
    def label(self) -> str:
        return f"G{self.gid}"

    def to_dict(self) -> dict:
        return {"global_id": self.label, "person_id": self.person_id, "person_name": self.person_name,
                "last_seen": self.last_seen, "sightings": [s.to_dict() for s in self.sightings[-20:]]}


@dataclass
class _Track:
    faces: list[np.ndarray] = field(default_factory=list)
    bodies: list[np.ndarray] = field(default_factory=list)
    gid: int | None = None
    last_seen: float = 0.0


class BodyEncoder:
    """Optional person re-ID network (ONNX, NCHW 256x128, ImageNet normalisation)."""

    def __init__(self) -> None:
        self.session = None
        path = settings.models_dir / "reid.onnx"
        if not path.exists():
            return
        try:
            import onnxruntime as ort

            from .face import onnx_providers
            self.session = ort.InferenceSession(str(path), providers=onnx_providers())
            self.input = self.session.get_inputs()[0].name
            log.info("Body re-ID model loaded: %s", path)
        except Exception:
            log.exception("could not load %s", path)
            self.session = None

    def __call__(self, crops: list[np.ndarray]) -> list[np.ndarray]:
        if self.session is None or not crops:
            return []
        mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
        batch = np.stack([((cv2.resize(c, (128, 256))[:, :, ::-1] / 255.0 - mean) / std).transpose(2, 0, 1)
                          for c in crops]).astype(np.float32)
        out = self.session.run(None, {self.input: batch})[0]
        return [_norm(o.reshape(-1)) for o in out]


class GlobalReID:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ids: dict[int, GlobalIdentity] = {}
        self.tracks: dict[tuple[int, int], _Track] = {}
        self.next_gid = 1
        self.body = BodyEncoder()

    # ---------- matching ----------
    def _best(self, sig: np.ndarray, attr: str, exclude: set[int]) -> tuple[int | None, float, float]:
        scores = []
        for g in self.ids.values():
            ref = getattr(g, attr)
            if ref is None or g.gid in exclude or ref.shape != sig.shape:
                continue
            scores.append((float(ref @ sig), g.gid))
        if not scores:
            return None, 0.0, 0.0
        scores.sort(reverse=True)
        return scores[0][1], scores[0][0], scores[1][0] if len(scores) > 1 else 0.0

    def _new(self) -> GlobalIdentity:
        g = GlobalIdentity(self.next_gid)
        self.ids[g.gid] = g
        self.next_gid += 1
        return g

    def observe(self, device_id: int, device_name: str, dets: list[Detection], img: np.ndarray | None,
                now: float | None = None) -> list[DetectedEvent]:
        """Called once per analysed frame. Sets d.global_id and returns 'seen_again' events."""
        now = now or time.time()
        events: list[DetectedEvent] = []
        body_crops: list[tuple[Detection, np.ndarray]] = []
        with self.lock:
            for d in dets:
                key = (device_id, d.track_id)
                t = self.tracks.setdefault(key, _Track())
                t.last_seen = now
                emb = getattr(d, "face_embedding", None)
                if emb is not None:
                    t.faces = (t.faces + [emb])[-MAX_TRACK_OBS:]
                if (self.body.session is not None and img is not None and d.source == "body" and t.gid is None
                        and d.conf >= 0.5 and d.height >= 96):
                    x1, y1, x2, y2 = map(int, d.bbox)
                    crop = img[max(0, y1):y2, max(0, x1):x2]
                    if crop.size:
                        body_crops.append((d, crop))
        bodies = self.body([c for _, c in body_crops]) if body_crops else []
        with self.lock:
            for (d, _), b in zip(body_crops, bodies):
                t = self.tracks[(device_id, d.track_id)]
                t.bodies = (t.bodies + [b])[-MAX_TRACK_OBS:]
            for d in dets:
                key = (device_id, d.track_id)
                t = self.tracks[key]
                if t.gid is None:
                    ev = self._assign(key, t, d, device_id, now)
                    if ev:
                        events.append(ev)
                g = self.ids.get(t.gid) if t.gid else None
                if g is None:
                    continue
                g.active.add(key)
                self._update_identity(g, t, d, device_id, device_name, now)
                d.global_id = g.label
            self._expire(now)
        return events

    def _assign(self, key, t: _Track, d: Detection, device_id: int, now: float) -> DetectedEvent | None:
        # ids bound to another live track on the same camera cannot be this person
        busy = {g.gid for g in self.ids.values() for (dev, tr) in g.active
                if dev == device_id and tr != key[1] and self.tracks.get((dev, tr), _Track()).last_seen > now - 2}
        gid, score, via = None, 0.0, None
        if d.person_id is not None:  # enrolled identity: strongest cue
            gid = next((g.gid for g in self.ids.values() if g.person_id == d.person_id and g.gid not in busy), None)
            via = "identity"
        if gid is None and len(t.faces) >= MIN_FACE_OBS:
            sig = _norm(np.mean(t.faces, axis=0))
            best, s1, s2 = self._best(sig, "face_sig", busy)
            if best is not None and s1 >= settings.reid_face_threshold and s1 - s2 >= 0.08:
                gid, score, via = best, s1, "face"
            elif d.person_id is None:
                gid, via = self._new().gid, "new"
        if gid is None and len(t.bodies) >= MIN_BODY_OBS and not t.faces:
            sig = _norm(np.mean(t.bodies, axis=0))
            best, s1, s2 = self._best(sig, "body_sig", busy)
            if best is not None and s1 >= settings.reid_body_threshold and s1 - s2 >= 0.05:
                gid, score, via = best, s1, "body"
            else:
                gid, via = self._new().gid, "new"
        if gid is None and d.person_id is not None:
            gid, via = self._new().gid, "new"
        if gid is None:
            return None
        t.gid = gid
        g = self.ids[gid]
        if via != "new" and g.sightings:
            prev = g.sightings[-1]
            return DetectedEvent("reid", "seen_again", round(score, 3) if score else 1.0, d.track_id, d.person_id, {
                "global_id": g.label, "via": via, "from_device": prev.device_id, "from_name": prev.device_name,
                "gap_seconds": round(now - prev.last, 1), "same_camera": prev.device_id == device_id})
        return None

    def _update_identity(self, g: GlobalIdentity, t: _Track, d: Detection, device_id: int, device_name: str, now: float) -> None:
        if t.faces:
            sig = _norm(np.mean(t.faces, axis=0))
            g.face_sig = sig if g.face_sig is None else _norm(0.8 * g.face_sig + 0.2 * sig)
        if t.bodies:
            sig = _norm(np.mean(t.bodies, axis=0))
            g.body_sig = sig if g.body_sig is None else _norm(0.8 * g.body_sig + 0.2 * sig)
        if d.person_id is not None:
            g.person_id, g.person_name = d.person_id, d.person_name
        if g.sightings and g.sightings[-1].device_id == device_id and now - g.sightings[-1].last < 10:
            g.sightings[-1].last = now
        else:
            g.sightings.append(Sighting(device_id, device_name, now, now))
            g.sightings = g.sightings[-100:]
        g.last_seen = now

    def _expire(self, now: float) -> None:
        for key in [k for k, t in self.tracks.items() if now - t.last_seen > 10]:
            t = self.tracks.pop(key)
            g = self.ids.get(t.gid) if t.gid else None
            if g:
                g.active.discard(key)
        window = settings.reid_window_minutes * 60
        for gid in [gid for gid, g in self.ids.items() if now - g.last_seen > window and not g.active]:
            del self.ids[gid]

    def recent(self, minutes: float = 30) -> list[dict]:
        cutoff = time.time() - minutes * 60
        with self.lock:
            return [g.to_dict() for g in sorted(self.ids.values(), key=lambda g: -g.last_seen) if g.last_seen >= cutoff]


_instance: GlobalReID | None = None
_instance_lock = threading.Lock()


def get_reid() -> GlobalReID:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = GlobalReID()
    return _instance
