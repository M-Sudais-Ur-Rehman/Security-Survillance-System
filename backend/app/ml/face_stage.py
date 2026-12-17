"""Live face stage of the pipeline: whole-frame face detection -> association with person tracks
-> quality gate -> embedding -> temporal identity voting.

Why whole-frame: YOLO person detection often misses a person whose face fills the frame (close to
the phone) because there is no body to see. Faces that do not fall inside any person box become
*face-only tracks* (Detection.source == "face", ids from 1_000_000) so they are still tracked,
identified, shown and recorded. When the person steps back and their body is detected, the
identity is carried over from the face-only track to the body track.
"""
from __future__ import annotations

import time

from ..config import settings
from .face import FaceObs, IdentityVoter, get_face_recognizer
from .types import DetectedEvent, Detection

FACE_TRACK_BASE = 1_000_000
FACE_TRACK_TTL = 2.0        # seconds a face-only track survives without a detection
IDENTITY_TTL = 30.0         # forget votes of tracks not seen for this long


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _inside(face_box, body_box) -> float:
    """Share of the face box that lies inside the body box."""
    x1, y1 = max(face_box[0], body_box[0]), max(face_box[1], body_box[1])
    x2, y2 = min(face_box[2], body_box[2]), min(face_box[3], body_box[3])
    area = max(1e-6, (face_box[2] - face_box[0]) * (face_box[3] - face_box[1]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / area


def face_in_body(face: FaceObs, d: Detection) -> bool:
    cx, cy = face.center
    x1, y1, x2, y2 = d.bbox
    h = y2 - y1
    fh = face.bbox[3] - face.bbox[1]
    if not (x1 <= cx <= x2 and y1 <= cy <= y2):
        # close to the camera YOLO's box often clips the top of the head: the face centre can sit on or just
        # above the box edge. Most of the face inside a head-and-shoulders box still means it is this person's.
        return _inside(face.bbox, d.bbox) >= 0.5 and h < 3.5 * fh
    # the face must be in the upper part of the body box, unless the box is just head+shoulders
    return (cy - y1) <= 0.45 * h or h < 3.5 * fh


class FaceStage:
    def __init__(self) -> None:
        self.rec = get_face_recognizer()
        self.voter = IdentityVoter(self.rec.threshold)
        self.frame_no = 0
        self.next_face_id = FACE_TRACK_BASE
        self.face_tracks: dict[int, tuple[tuple[float, float, float, float], float]] = {}  # id -> (bbox, last_seen)
        self.last_seen: dict[int, float] = {}
        self.timings: dict[str, float] = {}
        self.embed_count: dict[int, int] = {}

    @property
    def available(self) -> bool:
        return self.rec.available

    def _face_track_id(self, face: FaceObs, now: float) -> int:
        best, best_iou = None, 0.3
        for fid, (box, _) in self.face_tracks.items():
            iou = _iou(box, face.bbox)
            if iou > best_iou:
                best, best_iou = fid, iou
        if best is None:
            # fall back to centre distance (fast head motion at low fps)
            cx, cy = face.center
            for fid, (box, _) in self.face_tracks.items():
                bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                if abs(bx - cx) + abs(by - cy) < face.size:
                    best = fid
                    break
        if best is None:
            best = self.next_face_id
            self.next_face_id += 1
        self.face_tracks[best] = (face.bbox, now)
        return best

    def __call__(self, img, dets: list[Detection], now: float | None = None) -> tuple[list[Detection], list[DetectedEvent]]:
        """Mutates dets (identity, face box) and returns (extra face-only detections, events)."""
        now = now or time.time()
        self.frame_no += 1
        events: list[DetectedEvent] = []
        extra: list[Detection] = []
        for d in dets:
            self.last_seen[d.track_id] = now
        if not self.rec.available:
            return extra, events
        run_detector = self.frame_no % max(1, settings.face_every_n) == 0
        if run_detector:
            t0 = time.time()
            faces = self.rec.detect(img)
            self.timings["face_detect_ms"] = (time.time() - t0) * 1000
            # 1) associate faces with body tracks (largest face per body, smallest containing body per face)
            pairs: list[tuple[Detection, FaceObs]] = []
            used: set[int] = set()
            for face in sorted(faces, key=lambda f: -f.size):
                owners = [d for d in dets if d.track_id not in used and face_in_body(face, d)]
                if owners:
                    d = min(owners, key=lambda o: (o.bbox[2] - o.bbox[0]) * (o.bbox[3] - o.bbox[1]))
                    used.add(d.track_id)
                    pairs.append((d, face))
                    self._inherit_identity(d.track_id, face)
                elif face.size >= max(24, settings.face_min_px * 0.66):
                    fid = self._face_track_id(face, now)
                    x1, y1, x2, y2 = face.bbox
                    fw, fh = x2 - x1, y2 - y1
                    h, w = img.shape[:2]
                    box = (max(0.0, x1 - 0.35 * fw), max(0.0, y1 - 0.35 * fh), min(float(w), x2 + 0.35 * fw), min(float(h), y2 + 0.6 * fh))
                    fd = Detection(track_id=fid, bbox=box, conf=face.score, source="face")
                    extra.append(fd)
                    self.last_seen[fid] = now
                    pairs.append((fd, face))
            # 2) quality gate + embedding + voting
            t0 = time.time()
            has_gallery = bool(self.rec.gallery_ids)
            # cross-camera re-ID also needs embeddings of unknown faces (ArcFace only: SFace is too weak)
            reid = settings.reid_enabled and (self.rec.model_name or "").startswith("arcface")
            for d, face in pairs:
                # re-ID: dense embeddings until the track is characterised, then a periodic refresh
                n = self.embed_count.get(d.track_id, 0)
                want_reid = reid and (n < 4 or self.frame_no % 5 == 0)
                want = want_reid or (has_gallery and self.voter.should_embed(d.track_id, self.frame_no))
                self.rec.analyze(img, face, want_embedding=want)
                d.face_bbox, d.face_quality = face.bbox, face.quality
                d.face_embedding = face.embedding
                if face.embedding is not None:
                    self.embed_count[d.track_id] = n + 1
                if face.embedding is not None and has_gallery:
                    ranked = self.rec.match(face.embedding)
                    ident, newly = self.voter.add(d.track_id, ranked, self.frame_no)
                    if newly and ident:
                        events.append(DetectedEvent("person", "face_match", ident[2], d.track_id, ident[0],
                                                    {"name": ident[1], "face_quality": round(face.quality, 2),
                                                     "source": d.source}))
            self.timings["face_embed_ms"] = (time.time() - t0) * 1000
        # 3) apply confirmed identities (also on frames where the detector did not run)
        for d in list(dets) + extra:
            ident = self.voter.get(d.track_id)
            if ident:
                d.person_id, d.person_name, d.face_score = ident
        self._cleanup(now)
        return extra, events

    def _inherit_identity(self, body_id: int, face: FaceObs) -> None:
        """Person stepped back: carry a face-only track's identity over to the body track."""
        if self.voter.get(body_id):
            return
        for fid, (box, _) in self.face_tracks.items():
            if _iou(box, face.bbox) > 0.3 and self.voter.get(fid):
                self.voter.tracks[body_id] = self.voter.tracks[fid]
                return

    def _cleanup(self, now: float) -> None:
        for fid in [f for f, (_, t) in self.face_tracks.items() if now - t > FACE_TRACK_TTL]:
            del self.face_tracks[fid]
        stale = {t for t, seen in self.last_seen.items() if now - seen > IDENTITY_TTL}
        for t in stale:
            del self.last_seen[t]
            self.embed_count.pop(t, None)
        self.voter.forget(set(self.last_seen))
