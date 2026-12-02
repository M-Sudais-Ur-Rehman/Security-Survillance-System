"""Camera <-> wearable sensor fusion.

Answers two questions continuously:

1. Which camera track is the wearer of each wearable?  (linking)
   * face    : the wearable is assigned to an enrolled person (Device.person_id) and face
               recognition identifies that person on a camera track            -> score 0.95
   * motion  : the wearer's motion energy (std of |a| at 2 Hz) correlates with a track's
               image-plane speed over the last ~20 s, clearly better than any other track,
               on a camera close enough (GPS) to see the wearer                  -> score = r
   * manual  : an operator links them from the dashboard                         -> score 1.0
   Links expire when the track is gone for LINK_TTL_S.

2. Do the two sensor families agree?  (cross-confirmation)
   * IMU fall and camera fall on the linked (or a nearby, unlinked) track within
     FALL_WINDOW_S  -> fusion/fall_confirmed (critical, combined confidence)
   * camera fall on a linked track while the wearable shows no impact and the wearer
     keeps moving    -> fusion/fall_disputed (informational: likely a camera false alarm)
   * IMU running + camera running on the linked track -> fusion/running_confirmed

All times are server wall-clock seconds; wearable timestamps are mapped with each device's
clock offset (estimated in the pipeline from message arrival times).
"""
from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import numpy as np

from ..ml.geofence import haversine_m
from ..ml.types import DetectedEvent, Detection

log = logging.getLogger(__name__)

FALL_WINDOW_S = 6.0
LINK_TTL_S = 10.0
CORR_WINDOW_S = 20.0
CORR_MIN = 0.6
CORR_MARGIN = 0.15
CORR_HITS = 3
BIN_S = 0.5
MAX_CAMERA_DISTANCE_M = 80.0
CAMERA_FALL_ACTIONS = {"falling"}
SWITCH_MARGIN = 0.1  # a motion link only moves to another track that correlates clearly better
MAX_LAG_BINS = 2  # +-1 s of clock / latency tolerance in motion matching
ID_SWITCH_S = 3.0  # a new track within this time ...
ID_SWITCH_DIST = 0.6  # ... and this many body heights of where the linked track vanished inherits the link


@dataclass
class Link:
    wearable_id: int
    camera_id: int
    track_id: int
    method: str
    score: float
    since: float
    last_seen: float
    person_id: int | None = None

    def to_msg(self, linked: bool = True) -> dict:
        return {"type": "fusion_link", "wearable_id": self.wearable_id, "camera_id": self.camera_id,
                "track_id": self.track_id, "person_id": self.person_id, "score": round(self.score, 3),
                "method": self.method, "linked": linked, "since": self.since}


@dataclass
class WearableInfo:
    device_id: int
    name: str
    person_id: int | None = None
    person_name: str | None = None
    motion: Callable[[float], list[tuple[float, float]]] | None = None  # since(server t) -> [(server t, energy)]
    position: Callable[[], tuple[float, float] | None] | None = None
    activity: Callable[[], str] | None = None
    impacts: deque = field(default_factory=lambda: deque(maxlen=50))  # (server t, peak g)
    falls: deque = field(default_factory=lambda: deque(maxlen=20))  # (server t, conf, used)


@dataclass
class CameraInfo:
    device_id: int
    position: Callable[[], tuple[float, float] | None] | None = None
    tracks: dict[int, deque] = field(default_factory=dict)  # track -> deque[(t, cx/h, cy/h, action, person_id)]
    falls: deque = field(default_factory=lambda: deque(maxlen=50))  # (t, track_id, conf, used)


class FusionEngine:
    def __init__(self) -> None:
        self.wearables: dict[int, WearableInfo] = {}
        self.cameras: dict[int, CameraInfo] = {}
        self.links: dict[int, Link] = {}
        self.manual: dict[int, tuple[int, int]] = {}
        self.corr_hits: dict[tuple[int, int, int], int] = {}
        self.pending_disputes: list[tuple[float, int, int, int, float]] = []  # due, wearable, camera, track, t_fall
        self.last_corr = 0.0
        self.emit: Callable[[int, list[DetectedEvent]], Awaitable[None]] | None = None
        self.broadcast: Callable[[dict], Awaitable[None]] | None = None

    # ---------- registration ----------
    def register_wearable(self, info: WearableInfo) -> None:
        old = self.wearables.get(info.device_id)
        if old:
            info.impacts, info.falls = old.impacts, old.falls
        self.wearables[info.device_id] = info

    def register_camera(self, device_id: int, position=None) -> CameraInfo:
        cam = self.cameras.get(device_id)
        if cam is None:
            cam = self.cameras[device_id] = CameraInfo(device_id, position)
        elif position is not None:
            cam.position = position
        return cam

    def unregister(self, device_id: int) -> list[dict]:
        self.wearables.pop(device_id, None)
        self.cameras.pop(device_id, None)
        msgs = []
        for wid, link in list(self.links.items()):
            if wid == device_id or link.camera_id == device_id:
                msgs.append(self.links.pop(wid).to_msg(linked=False))
        return msgs

    def set_manual_link(self, wearable_id: int, camera_id: int | None, track_id: int | None) -> None:
        if camera_id is None or track_id is None:
            self.manual.pop(wearable_id, None)
            self.links.pop(wearable_id, None)
        else:
            self.manual[wearable_id] = (camera_id, track_id)

    def link_for_track(self, camera_id: int, track_id: int) -> Link | None:
        for link in self.links.values():
            if link.camera_id == camera_id and link.track_id == track_id:
                return link
        return None

    # ---------- inputs ----------
    def observe_camera(self, camera_id: int, dets: list[Detection], events: list[DetectedEvent],
                       now: float | None = None) -> tuple[list[DetectedEvent], list[dict]]:
        """Called after each analysed frame. Returns (fused events for this camera, link messages)."""
        now = now or time.time()
        cam = self.register_camera(camera_id)
        msgs: list[dict] = []
        fused: list[DetectedEvent] = []
        for d in dets:
            h = max(d.height, 1.0)
            cx, cy = d.center
            cam.tracks.setdefault(d.track_id, deque(maxlen=int(CORR_WINDOW_S * 15))).append(
                (now, cx / h, cy / h, d.action, d.person_id))
        for tid in [t for t, q in cam.tracks.items() if now - q[-1][0] > LINK_TTL_S * 3]:
            del cam.tracks[tid]

        # face / manual links
        for d in dets:
            for w in self.wearables.values():
                if w.device_id == camera_id:
                    continue  # a body camera never sees its own wearer
                manual = self.manual.get(w.device_id)
                if manual == (camera_id, d.track_id):
                    msgs += self._set_link(w, camera_id, d.track_id, "manual", 1.0, now)
                elif w.person_id is not None and d.person_id == w.person_id:
                    msgs += self._set_link(w, camera_id, d.track_id, "face", 0.95, now)
        live = {d.track_id for d in dets}
        for link in self.links.values():
            if link.camera_id == camera_id and link.track_id in live:
                link.last_seen = now
        msgs += self._recover_id_switch(cam, dets, live, now)
        msgs += self._expire(now)

        # camera falls
        for ev in events:
            if ev.type == "fall" or (ev.category == "action" and ev.type in CAMERA_FALL_ACTIONS):
                if ev.track_id is None or any(abs(t - now) < 2.0 and tr == ev.track_id for t, tr, *_ in cam.falls):
                    continue
                cam.falls.append([now, ev.track_id, ev.confidence, False])
                fused += self._match_camera_fall(cam, ev.track_id, ev.confidence, now)
            if ev.category in ("action", "anomaly") and ev.type == "running" and ev.track_id is not None:
                link = self.link_for_track(camera_id, ev.track_id)
                if link and self.wearables.get(link.wearable_id) and self._activity(link.wearable_id) == "running":
                    fused.append(DetectedEvent("fusion", "running_confirmed", min(0.99, ev.confidence + 0.2), ev.track_id,
                                               link.person_id, {"wearable_id": link.wearable_id, "camera_id": camera_id}))

        if now - self.last_corr >= 2.0:
            self.last_corr = now
            msgs += self._correlate(now)
        # annotate detections for the dashboard overlay
        for d in dets:
            link = self.link_for_track(camera_id, d.track_id)
            if link:
                w = self.wearables.get(link.wearable_id)
                d.wearable_id = link.wearable_id
                d.wearer_name = (w.person_name or w.name) if w else None
        return fused, msgs

    def observe_wearable_events(self, wearable_id: int, events: list[DetectedEvent], t_offset: float,
                                now: float | None = None) -> list[tuple[int, DetectedEvent]]:
        """IMU events from a wearable (times in device clock + t_offset = server clock).

        Returns fused events as (device_id to attribute them to, event)."""
        now = now or time.time()
        w = self.wearables.get(wearable_id)
        if not w:
            return []
        out: list[tuple[int, DetectedEvent]] = []
        for ev in events:
            if ev.category != "imu":
                continue
            t_imp = ev.data.get("t_impact")
            t_srv = (t_imp + t_offset) if t_imp is not None else now - 2.5
            if ev.type in ("fall", "device_dropped"):
                w.impacts.append((t_srv, ev.data.get("peak_g", 0.0)))
            if ev.type == "fall":
                entry = [t_srv, ev.confidence, False]
                w.falls.append(entry)
                out += self._match_imu_fall(w, entry)
        return out

    def note_impact(self, wearable_id: int, t_srv: float, peak_g: float) -> None:
        w = self.wearables.get(wearable_id)
        if w:
            w.impacts.append((t_srv, peak_g))

    def tick(self, now: float | None = None) -> list[tuple[int, DetectedEvent]]:
        """Resolve delayed checks (disputed camera falls). Call about once per second."""
        now = now or time.time()
        out = []
        keep = []
        for due, wid, cid, tid, t_fall in self.pending_disputes:
            if now < due:
                keep.append((due, wid, cid, tid, t_fall))
                continue
            w = self.wearables.get(wid)
            cam = self.cameras.get(cid)
            if not w or not cam:
                continue
            confirmed = any(abs(t - t_fall) < FALL_WINDOW_S and used for t, tr, _c, used in cam.falls if tr == tid)
            impact = any(abs(t - t_fall) < FALL_WINDOW_S and g > 1.8 for t, g in w.impacts)
            energy = [e for t, e in (w.motion(t_fall - 1) if w.motion else []) if t <= t_fall + 5]
            moving = bool(energy) and float(np.mean(energy)) > 0.08
            if not confirmed and not impact and moving:
                out.append((cid, DetectedEvent("fusion", "fall_disputed", 0.7, tid, None, {
                    "wearable_id": wid, "camera_id": cid, "reason": "wearer kept moving and the wearable felt no impact",
                    "wearer_motion_g": round(float(np.mean(energy)), 3)})))
        self.pending_disputes = keep
        return out

    # ---------- internals ----------
    def _activity(self, wearable_id: int) -> str | None:
        w = self.wearables.get(wearable_id)
        return w.activity() if w and w.activity else None

    def _set_link(self, w: WearableInfo, camera_id: int, track_id: int, method: str, score: float, now: float) -> list[dict]:
        cur = self.links.get(w.device_id)
        if cur and cur.camera_id == camera_id and cur.track_id == track_id:
            cur.last_seen = now
            if score >= cur.score:
                cur.score, cur.method = score, method
            return []
        if cur and now - cur.last_seen < LINK_TTL_S:
            if cur.score > score:
                return []  # keep the stronger existing link while it is alive
            if method == "motion" and cur.method == "motion" and score < cur.score + SWITCH_MARGIN:
                return []  # hysteresis: do not flip between two similar-looking tracks
        msgs: list[dict] = []
        # one wearer per track: the stronger claim wins
        other = self.link_for_track(camera_id, track_id)
        if other and other.wearable_id != w.device_id:
            if other.score >= score and now - other.last_seen < LINK_TTL_S:
                return []
            msgs.append(self.links.pop(other.wearable_id).to_msg(linked=False))
        link = Link(w.device_id, camera_id, track_id, method, score, now, now, w.person_id)
        self.links[w.device_id] = link
        log.info("wearable %s linked to camera %s track %s (%s %.2f)", w.device_id, camera_id, track_id, method, score)
        return msgs + [link.to_msg()]

    def _recover_id_switch(self, cam: CameraInfo, dets: list[Detection], live: set[int], now: float) -> list[dict]:
        """The tracker sometimes gives a person a new ID after an occlusion. If a linked track vanished
        and a brand-new track starts where it was last seen, move the link instead of losing it."""
        msgs = []
        for link in list(self.links.values()):
            if link.camera_id != cam.device_id or link.track_id in live or now - link.last_seen > ID_SWITCH_S:
                continue
            q = cam.tracks.get(link.track_id)
            if not q:
                continue
            _, lx, ly, *_ = q[-1]
            best = None
            for d in dets:
                nq = cam.tracks.get(d.track_id)
                if d.track_id == link.track_id or not nq or nq[0][0] < link.last_seen - 0.5 or len(nq) > 10:
                    continue  # only tracks that started after the linked one disappeared
                if self.link_for_track(cam.device_id, d.track_id):
                    continue
                _, nx, ny, *_ = nq[0]
                dist = math.hypot(nx - lx, ny - ly)  # in body heights
                if dist < ID_SWITCH_DIST and (best is None or dist < best[0]):
                    best = (dist, d.track_id)
            if best:
                msgs.append(link.to_msg(linked=False))
                link.track_id, link.last_seen = best[1], now
                link.score = round(link.score * 0.95, 3)
                msgs.append({**link.to_msg(), "reason": "track_id_switch"})
        return msgs

    def _expire(self, now: float) -> list[dict]:
        msgs = []
        for wid, link in list(self.links.items()):
            if now - link.last_seen > LINK_TTL_S:
                msgs.append(self.links.pop(wid).to_msg(linked=False))
        return msgs

    def _near(self, w: WearableInfo, cam: CameraInfo) -> bool:
        wp = w.position() if w.position else None
        cp = cam.position() if cam.position else None
        if not wp or not cp:
            return True  # unknown: do not exclude
        return haversine_m(wp[0], wp[1], cp[0], cp[1]) <= MAX_CAMERA_DISTANCE_M

    def _candidates(self, w: WearableInfo, camera_id: int | None = None) -> list[tuple[int, int]]:
        link = self.links.get(w.device_id)
        if link:
            return [(link.camera_id, link.track_id)]
        out = []
        for cam in self.cameras.values():
            if (camera_id is not None and cam.device_id != camera_id) or cam.device_id == w.device_id:
                continue
            if self._near(w, cam):
                out += [(cam.device_id, tid) for tid in cam.tracks]
        return out

    def _match_imu_fall(self, w: WearableInfo, entry: list) -> list[tuple[int, DetectedEvent]]:
        t_fall, conf, _ = entry
        cands = set(self._candidates(w))
        for cam in self.cameras.values():
            for cf in cam.falls:
                t, tid, cconf, used = cf
                if not used and (cam.device_id, tid) in cands and abs(t - t_fall) <= FALL_WINDOW_S:
                    cf[3] = entry[2] = True
                    return [(cam.device_id, self._confirmed(w, cam.device_id, tid, conf, cconf, t_fall, t))]
        return []

    def _match_camera_fall(self, cam: CameraInfo, track_id: int, cconf: float, now: float) -> list[DetectedEvent]:
        link = self.link_for_track(cam.device_id, track_id)
        wearables = [self.wearables[link.wearable_id]] if link and link.wearable_id in self.wearables else [
            w for w in self.wearables.values()
            if w.device_id not in self.links and w.device_id != cam.device_id and self._near(w, cam)]
        for w in wearables:
            for entry in w.falls:
                t, conf, used = entry
                if not used and abs(t - now) <= FALL_WINDOW_S:
                    entry[2] = True
                    cam.falls[-1][3] = True
                    return [self._confirmed(w, cam.device_id, track_id, conf, cconf, t, now)]
        if link:  # wait for the wearable's decision window, then judge
            self.pending_disputes.append((now + FALL_WINDOW_S, link.wearable_id, cam.device_id, track_id, now))
        return []

    def _confirmed(self, w: WearableInfo, camera_id: int, track_id: int, iconf: float, cconf: float,
                   t_imu: float, t_cam: float) -> DetectedEvent:
        conf = 1 - (1 - iconf) * (1 - cconf)
        return DetectedEvent("fusion", "fall_confirmed", round(conf, 3), track_id, w.person_id, {
            "wearable_id": w.device_id, "wearer": w.person_name or w.name, "camera_id": camera_id,
            "imu_confidence": round(iconf, 3), "camera_confidence": round(cconf, 3), "dt_s": round(t_cam - t_imu, 2)})

    def _correlate(self, now: float) -> list[dict]:
        msgs = []
        bins = np.arange(now - CORR_WINDOW_S, now + 1e-9, BIN_S)
        for w in self.wearables.values():
            if not w.motion or self.links.get(w.device_id, None) and self.links[w.device_id].method in ("face", "manual"):
                continue
            ws = w.motion(now - CORR_WINDOW_S)
            if len(ws) < 10:
                continue
            wt, we = np.array([s[0] for s in ws]), np.array([s[1] for s in ws])
            wb = np.interp(bins, wt, we, left=np.nan, right=np.nan)
            scores: list[tuple[float, int, int]] = []
            for cam in self.cameras.values():
                if cam.device_id == w.device_id or not self._near(w, cam):
                    continue
                for tid, q in cam.tracks.items():
                    sp = _track_speed(q, bins)
                    r = _lagged_corr(wb, sp)
                    if r is not None:
                        scores.append((r, cam.device_id, tid))
            if not scores:
                continue
            scores.sort(reverse=True)
            r, cid, tid = scores[0]
            second = scores[1][0] if len(scores) > 1 else -1.0
            key = (w.device_id, cid, tid)
            if r >= CORR_MIN and r - second >= CORR_MARGIN:
                self.corr_hits = {k: v for k, v in self.corr_hits.items() if k[0] != w.device_id or k == key}
                self.corr_hits[key] = self.corr_hits.get(key, 0) + 1
                if self.corr_hits[key] >= CORR_HITS:
                    msgs += self._set_link(w, cid, tid, "motion", r, now)
        return msgs

    def links_json(self) -> list[dict]:
        return [link.to_msg() for link in self.links.values()]


def _lagged_corr(wb: np.ndarray, sp: np.ndarray, max_lag: int = MAX_LAG_BINS) -> float | None:
    """Best Pearson r over small time shifts, so residual clock offset / camera latency
    (up to about a second) between the wearable and the camera does not hide a match."""
    best = None
    n = len(wb)
    for lag in range(-max_lag, max_lag + 1):
        a = wb[max(0, lag):n + min(0, lag)]
        b = sp[max(0, -lag):n - max(0, lag)]
        ok = ~np.isnan(a) & ~np.isnan(b)
        if ok.sum() < 12 or np.std(a[ok]) < 0.02 or np.std(b[ok]) < 0.05:
            continue
        r = float(np.corrcoef(a[ok], b[ok])[0, 1])
        if not math.isnan(r) and (best is None or r > best):
            best = r
    return best


def _track_speed(q: deque, bins: np.ndarray) -> np.ndarray:
    """Image-plane speed of a track (body heights / s), resampled onto bins (NaN where unseen)."""
    if len(q) < 3:
        return np.full(len(bins), np.nan)
    arr = np.array([(t, x, y) for t, x, y, *_ in q])
    t, x, y = arr[:, 0], arr[:, 1], arr[:, 2]
    dt = np.diff(t)
    dt[dt <= 0] = 1e-3
    v = np.hypot(np.diff(x), np.diff(y)) / dt
    tm = (t[1:] + t[:-1]) / 2
    # smooth over ~1 s to suppress detector jitter
    k = max(1, int(round(1.0 / max(np.median(dt), 1e-3))))
    if k > 1 and len(v) > k:
        v = np.convolve(v, np.ones(k) / k, mode="same")
    out = np.interp(bins, tm, v, left=np.nan, right=np.nan)
    return out


fusion = FusionEngine()
