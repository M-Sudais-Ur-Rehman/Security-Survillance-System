"""GPS processing for one device: Kalman smoothing, speed/heading, zones, loitering, routes.

Pipeline per fix:
  raw fix -> sanity checks (accuracy, timestamps) -> constant-velocity Kalman filter in a local
  metric frame with Mahalanobis outlier gating -> filtered position/speed/heading
  -> zone logic (enter / exit / dwell, debounced, accuracy-aware hysteresis)
  -> loitering (stays within a small radius for a long time)
  -> route corridor (deviation / rejoin), speeding, GPS loss.

Everything is pure Python and deterministic so it can be unit tested with synthetic tracks.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .geofence import LocalFrame, distance_to_polyline_m, haversine_m, zone_distance_m
from .types import DetectedEvent

CHI2_2DOF_999 = 13.8  # 99.9 % gate for a 2-D innovation


@dataclass
class GpsConfig:
    max_accuracy_m: float = 75.0  # fixes worse than this are ignored for decisions
    process_accel: float = 1.5  # m/s^2, CV-model process noise (walking/running people)
    moving_speed: float = 0.6  # m/s, above this the device counts as moving
    loiter_radius_m: float = 25.0
    loiter_seconds: float = 300.0
    speed_limit_mps: float = 0.0  # 0 = disabled
    gps_lost_seconds: float = 60.0
    zone_confirm_fixes: int = 2  # debounce for zone/route transitions
    max_jump_resets: int = 3  # consistent rejected fixes before the filter re-initialises
    coarse_hold_s: float = 30.0  # after a good fix, ignore coarse (network / Wi-Fi) fixes for this long
    reject_window_s: float = 15.0  # rejected fixes older than this no longer count towards a re-init


@dataclass
class Zone:
    id: int
    name: str
    polygon: list[list[float]] | None = None
    center: list[float] | None = None
    radius_m: float | None = None
    mode: str = "inside"  # inside: alert on enter | outside: alert on exit | both
    dwell_seconds: float | None = None


@dataclass
class Route:
    id: int
    name: str
    polyline: list[list[float]]
    corridor_m: float = 30.0


@dataclass
class GpsState:
    lat: float
    lon: float
    raw_lat: float
    raw_lon: float
    accuracy: float
    speed: float
    heading: float | None
    altitude: float | None
    t: float
    moving: bool
    zones: list[int] = field(default_factory=list)
    accepted: bool = True
    route_offset_m: float | None = None
    fix_accuracy: float | None = None  # accuracy the phone reported for this fix

    def to_msg(self) -> dict:
        return {"lat": round(self.lat, 7), "lon": round(self.lon, 7), "raw_lat": self.raw_lat,
                "raw_lon": self.raw_lon, "accuracy": round(self.accuracy, 1), "speed": round(self.speed, 2),
                "heading": None if self.heading is None else round(self.heading, 1), "altitude": self.altitude,
                "t": int(self.t * 1000), "moving": self.moving, "zones": self.zones, "accepted": self.accepted,
                "fix_accuracy": None if self.fix_accuracy is None else round(self.fix_accuracy, 1),
                "route_offset_m": None if self.route_offset_m is None else round(self.route_offset_m, 1)}


class KalmanCV:
    """2-D constant-velocity Kalman filter. State [x, y, vx, vy] in metres / m/s."""

    def __init__(self, q_accel: float) -> None:
        self.q = q_accel
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.t: float | None = None
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def reset(self, x: float, y: float, t: float, acc: float, vx: float = 0.0, vy: float = 0.0) -> None:
        self.x = np.array([x, y, vx, vy], float)
        self.P = np.diag([acc ** 2, acc ** 2, 4.0, 4.0])
        self.t = t

    def predict(self, t: float) -> None:
        dt = max(0.0, min(t - self.t, 30.0))
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.q ** 2
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * q
        self.t = t

    def innovation(self, x: float, y: float, acc: float) -> tuple[np.ndarray, np.ndarray, float]:
        R = np.eye(2) * acc ** 2
        z = np.array([x, y])
        yv = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        d2 = float(yv @ np.linalg.solve(S, yv))
        return yv, S, d2

    def update(self, yv: np.ndarray, S: np.ndarray) -> None:
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ yv
        self.P = (np.eye(4) - K @ self.H) @ self.P


class GpsAnalyzer:
    def __init__(self, cfg: GpsConfig | None = None) -> None:
        self.cfg = cfg or GpsConfig()
        self.frame: LocalFrame | None = None
        self.kf = KalmanCV(self.cfg.process_accel)
        self.rejects = 0
        self.rejected: deque[tuple[float, float, float, float]] = deque(maxlen=20)  # t, x, y, acc
        self.quality_m = 0.0  # typical accuracy of the fixes the current estimate is built from
        self.last_good_t: float | None = None  # last accepted fix within max_accuracy_m
        self.last_accept_t: float | None = None
        self.state: GpsState | None = None
        self.last_fix_t: float | None = None
        self.lost_reported = False
        self.zones: list[Zone] = []
        self.route: Route | None = None
        # zone bookkeeping: id -> (inside, entered_at, dwell_reported); pending transitions for debounce
        self.zone_state: dict[int, tuple[bool, float, bool]] = {}
        self.zone_pending: dict[int, int] = {}
        self.off_route = False
        self.route_pending = 0
        self.loiter_anchor: tuple[float, float, float] | None = None  # x, y, since
        self.loiter_reported = False
        self.recent: deque[tuple[float, float, float]] = deque(maxlen=600)  # t, x, y (filtered)
        self.speeding = False
        self.odometer_m = 0.0
        self.still_until = 0.0  # zero-velocity hint from the wearable IMU (server time)

    def set_still(self, still: bool, now: float, hold_s: float = 3.0) -> None:
        """Wearable says the wearer is not moving (standing / sitting / lying, low motion energy).

        Indoors GPS wanders by tens of metres while a person sits still; with this hint the filter
        holds position (zero-velocity update) instead of following the drift, which also prevents
        false zone exits, route deviations and broken loitering detection."""
        self.still_until = now + hold_s if still else 0.0

    # ---------- configuration ----------
    def set_zones(self, zones: list[Zone]) -> None:
        ids = {z.id for z in zones}
        self.zones = zones
        for zid in list(self.zone_state):
            if zid not in ids:
                self.zone_state.pop(zid, None)
                self.zone_pending.pop(zid, None)

    def set_route(self, route: Route | None) -> None:
        if (route and self.route and route.id == self.route.id and route.polyline == self.route.polyline):
            self.route.corridor_m = route.corridor_m
            return
        self.route = route
        self.off_route = False
        self.route_pending = 0

    # ---------- input ----------
    def add_fix(self, msg: dict, now: float | None = None) -> tuple[GpsState | None, list[DetectedEvent]]:
        """Process one fix {lat, lon, accuracy, speed, heading, altitude, t(ms)}."""
        try:
            lat, lon = float(msg["lat"]), float(msg["lon"])
        except (KeyError, TypeError, ValueError):
            return None, []
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
            return None, []
        acc = float(msg.get("accuracy") or 20.0)
        acc = max(acc, 3.0)
        t = float(msg["t"]) / 1000.0 if msg.get("t") else (now or 0.0)
        dev_speed = msg.get("speed")
        # a seated wearer in a vehicle is "still" for the IMU but moving: trust a clear Doppler speed
        still = (now is not None and now <= self.still_until
                 and not (dev_speed is not None and dev_speed > 2.0 and acc < 30))
        acc_eff = acc * 3.0 if still else acc
        if self.last_fix_t is not None and t <= self.last_fix_t:
            return self.state, []  # duplicate / out-of-order fix
        self.last_fix_t = t
        self.lost_reported = False
        events: list[DetectedEvent] = []

        if self.frame is None:
            self.frame = LocalFrame(lat, lon)
        x, y = self.frame.to_xy(lat, lon)
        accepted = self._filter(x, y, t, acc, acc_eff, still)

        fx, fy, vx, vy = self.kf.x
        speed = math.hypot(vx, vy)
        if still:
            dev_speed = 0.0
        if dev_speed is not None and dev_speed >= 0 and acc < 30:
            speed = 0.5 * speed + 0.5 * float(dev_speed)  # Doppler speed from the chip is good; blend
        heading = (math.degrees(math.atan2(vx, vy)) + 360) % 360 if speed > self.cfg.moving_speed else msg.get("heading")
        flat, flon = self.frame.to_latlon(fx, fy)
        if self.recent:
            _, px, py = self.recent[-1]
            self.odometer_m += math.hypot(fx - px, fy - py) if speed > self.cfg.moving_speed else 0.0
        self.recent.append((t, fx, fy))

        # accuracy of the position we publish: the fix's own when it was used, else the estimate's
        est_acc = acc if accepted else max(3.0, min(self.quality_m or acc, acc))
        st = GpsState(lat=flat, lon=flon, raw_lat=lat, raw_lon=lon, accuracy=est_acc, speed=speed, heading=heading,
                      altitude=msg.get("altitude"), t=t, moving=speed > self.cfg.moving_speed, accepted=accepted,
                      fix_accuracy=acc)
        self.state = st
        if est_acc <= self.cfg.max_accuracy_m:
            events += self._zones(st)
            events += self._loiter(st, fx, fy)
            events += self._route(st)
            events += self._speed(st)
        st.zones = [zid for zid, (inside, *_r) in self.zone_state.items() if inside]
        return st, events

    def _reset(self, x: float, y: float, t: float, acc: float) -> None:
        self.kf.reset(x, y, t, acc)
        self.rejects = 0
        self.rejected.clear()
        self.quality_m = acc
        self._accepted(t, acc)

    def _accepted(self, t: float, acc: float) -> None:
        self.last_accept_t = t
        if acc <= self.cfg.max_accuracy_m:
            self.last_good_t = t

    def _filter(self, x: float, y: float, t: float, acc: float, acc_eff: float, still: bool) -> bool:
        """Feed one fix (local metres) to the Kalman filter. Returns whether it was used.

        Phones first report coarse network / Wi-Fi positions (often biased by a few hundred metres)
        and only later a real GPS lock, and they keep mixing the two indoors. So:
          * coarse fixes (> max_accuracy_m) are ignored while a good fix was seen recently;
          * a run of rejected fixes that agree with each other re-initialises the filter when they
            come from a clearly better source than the current estimate (even while the wearer is
            still: otherwise a phone lying on a desk stays locked on its first Wi-Fi fix forever),
            when the device is moving, or when nothing has been accepted for a while."""
        cfg = self.cfg
        if self.kf.x is None:
            self._reset(x, y, t, acc)
            return True
        self.kf.predict(t)
        coarse = acc > cfg.max_accuracy_m
        if coarse and self.last_good_t is not None and t - self.last_good_t < cfg.coarse_hold_s:
            return False  # a GPS-grade fix is available: network fixes would only pull us off
        if acc > cfg.max_accuracy_m * 2 and acc > self.quality_m * 1.5:
            return False  # useless fix, keep the prediction
        yv, S, d2 = self.kf.innovation(x, y, acc_eff)
        if d2 <= CHI2_2DOF_999:
            self.kf.update(yv, S)
            self.rejects = 0
            self.quality_m = 0.8 * self.quality_m + 0.2 * acc
            # a comparable fix agrees with the estimate: earlier rejects of that quality were outliers
            if self.rejected:
                self.rejected = deque((r for r in self.rejected if r[3] < acc / 1.5), maxlen=20)
            self._accepted(t, acc)
            self._zupt(still)
            return True
        # outlier: remember it and see whether the rejected fixes now tell a consistent story
        self.rejects += 1
        self.rejected.append((t, x, y, acc))
        while self.rejected and t - self.rejected[0][0] > cfg.reject_window_s:
            self.rejected.popleft()
        run = [r for r in self.rejected
               if math.hypot(r[1] - x, r[2] - y) <= 2 * max(r[3], acc) + 10]
        if len(run) >= cfg.max_jump_resets:
            run_acc = float(np.median([r[3] for r in run]))
            better = run_acc <= 0.5 * self.quality_m
            similar = run_acc <= 2.0 * self.quality_m
            starved = self.last_accept_t is None or t - self.last_accept_t > cfg.coarse_hold_s
            if better or (similar and not still) or starved:
                self._reset(x, y, t, acc)
                self._zupt(still)
                return True
        self._zupt(still)
        return False

    def _zupt(self, still: bool) -> None:
        if still:  # zero-velocity update
            self.kf.x[2:] = 0.0
            self.kf.P[2:, 2:] = np.eye(2) * 0.05
            self.kf.P[0:2, 2:] = self.kf.P[2:, 0:2] = 0.0

    def tick(self, now: float) -> list[DetectedEvent]:
        """Call periodically (e.g. every few seconds) to detect GPS loss and zone dwell without new fixes."""
        events: list[DetectedEvent] = []
        if self.last_fix_t is not None and not self.lost_reported and now - self.last_fix_t > self.cfg.gps_lost_seconds:
            self.lost_reported = True
            events.append(DetectedEvent("gps", "gps_lost", 0.9, data={"seconds": round(now - self.last_fix_t)}))
        return events

    # ---------- detectors ----------
    def _zones(self, st: GpsState) -> list[DetectedEvent]:
        events = []
        for z in self.zones:
            d = zone_distance_m(st.lat, st.lon, z.polygon, z.center, z.radius_m)
            if math.isinf(d):
                continue
            prev = self.zone_state.get(z.id)
            # hysteresis band: decisions near the boundary need the error circle to clear it
            band = min(st.accuracy, 20.0) * 0.5
            if prev is None:
                self.zone_state[z.id] = (d < 0, st.t, False)
                continue
            inside, since, dwell_done = prev
            want = inside
            if inside and d > band:
                want = False
            elif not inside and d < -band:
                want = True
            if want != inside:
                n = self.zone_pending.get(z.id, 0) + 1
                self.zone_pending[z.id] = n
                if n >= self.cfg.zone_confirm_fixes:
                    self.zone_pending[z.id] = 0
                    self.zone_state[z.id] = (want, st.t, False)
                    etype = "enter" if want else "exit"
                    alerting = (z.mode == "both") or (want and z.mode == "inside") or (not want and z.mode == "outside")
                    data = {"geofence": z.name, "geofence_id": z.id, "inside": want, "alerting": alerting,
                            "distance_m": round(abs(d), 1)}
                    events.append(DetectedEvent("geofence", etype, 0.95, data=data))
                    if alerting:  # keep the skeleton's "breach" type so existing rules still fire
                        events.append(DetectedEvent("geofence", "breach", 0.95, data=data))
                continue
            self.zone_pending[z.id] = 0
            if inside and z.dwell_seconds and not dwell_done and st.t - since >= z.dwell_seconds:
                self.zone_state[z.id] = (True, since, True)
                events.append(DetectedEvent("geofence", "dwell", 0.9, data={
                    "geofence": z.name, "geofence_id": z.id, "seconds": round(st.t - since)}))
        return events

    def _loiter(self, st: GpsState, x: float, y: float) -> list[DetectedEvent]:
        if self.loiter_anchor is None:
            self.loiter_anchor = (x, y, st.t)
            return []
        ax, ay, since = self.loiter_anchor
        r = self.cfg.loiter_radius_m + min(st.accuracy, 20.0) * 0.5
        if math.hypot(x - ax, y - ay) > r:
            self.loiter_anchor = (x, y, st.t)
            self.loiter_reported = False
            return []
        # slowly re-centre the anchor so GPS drift does not break a long stay
        self.loiter_anchor = (ax * 0.95 + x * 0.05, ay * 0.95 + y * 0.05, since)
        if not self.loiter_reported and st.t - since >= self.cfg.loiter_seconds:
            self.loiter_reported = True
            lat, lon = self.frame.to_latlon(ax, ay)
            return [DetectedEvent("gps", "loitering", 0.8, data={
                "seconds": round(st.t - since), "radius_m": self.cfg.loiter_radius_m,
                "lat": round(lat, 6), "lon": round(lon, 6)})]
        return []

    def _route(self, st: GpsState) -> list[DetectedEvent]:
        if not self.route or len(self.route.polyline) < 2:
            st.route_offset_m = None
            return []
        d, along = distance_to_polyline_m(st.lat, st.lon, self.route.polyline)
        st.route_offset_m = d
        limit = self.route.corridor_m + min(st.accuracy, 20.0) * 0.5
        want_off = d > limit if not self.off_route else d > self.route.corridor_m * 0.7
        if want_off == self.off_route:
            self.route_pending = 0
            return []
        self.route_pending += 1
        if self.route_pending < self.cfg.zone_confirm_fixes:
            return []
        self.route_pending = 0
        self.off_route = want_off
        data = {"route": self.route.name, "route_id": self.route.id, "offset_m": round(d, 1),
                "progress_m": round(along, 1)}
        return [DetectedEvent("gps", "route_deviation" if want_off else "route_rejoined", 0.9, data=data)]

    def _speed(self, st: GpsState) -> list[DetectedEvent]:
        lim = self.cfg.speed_limit_mps
        if lim <= 0:
            return []
        if not self.speeding and st.speed > lim and st.accuracy < 30:
            self.speeding = True
            return [DetectedEvent("gps", "speeding", 0.8, data={"speed": round(st.speed, 2), "limit": lim})]
        if self.speeding and st.speed < lim * 0.8:
            self.speeding = False
        return []

    def distance_to(self, lat: float, lon: float) -> float | None:
        if not self.state:
            return None
        return haversine_m(self.state.lat, self.state.lon, lat, lon)
