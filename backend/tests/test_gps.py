import math

import numpy as np

from app.ml.geofence import LocalFrame, distance_to_polyline_m, haversine_m, zone_distance_m
from app.ml.gps import GpsAnalyzer, GpsConfig, Route, Zone
from app.sim.imu_synth import gps_track

LAT0, LON0 = 33.6844, 73.0479
F = LocalFrame(LAT0, LON0)


def ll(x, y):
    return list(F.to_latlon(x, y))


def run(an, fixes):
    evs, states = [], []
    for f in fixes:
        st, e = an.add_fix(f)
        evs += e
        if st:
            states.append(st)
    return states, evs


def test_geometry():
    assert abs(haversine_m(LAT0, LON0, *ll(300, 400)) - 500) < 1.0
    square = [ll(-50, -50), ll(50, -50), ll(50, 50), ll(-50, 50)]
    assert zone_distance_m(LAT0, LON0, square) < -49
    assert abs(zone_distance_m(*ll(80, 0), square) - 30) < 0.5
    assert abs(zone_distance_m(*ll(0, 130), None, [LAT0, LON0], 100) - 30) < 0.5
    d, along = distance_to_polyline_m(*ll(50, 10), [ll(0, 0), ll(100, 0)])
    assert abs(d - 10) < 0.2 and abs(along - 50) < 0.5


def test_kalman_reduces_noise_and_estimates_speed():
    fixes = gps_track(LAT0, LON0, [(0, 0), (300, 0)], speed=1.5, noise_m=6, seed=1)
    states, _ = run(GpsAnalyzer(), fixes)
    raw_err, kf_err = [], []
    for k, st in enumerate(states[20:], 20):
        true = ll(300 * k / len(fixes), 0)
        raw_err.append(haversine_m(st.raw_lat, st.raw_lon, *true))
        kf_err.append(haversine_m(st.lat, st.lon, *true))
    assert np.mean(kf_err) < 0.7 * np.mean(raw_err)
    assert abs(np.median([s.speed for s in states[20:]]) - 1.5) < 0.4
    assert all(s.moving for s in states[30:])


def test_outlier_rejected_and_real_jump_accepted():
    fixes = gps_track(LAT0, LON0, [(0, 0), (60, 0)], speed=1.0, noise_m=3, seed=2)
    spike = dict(fixes[30])
    spike["lat"], spike["lon"] = ll(500, 500)
    spike["accuracy"] = 5
    fixes.insert(30, spike)
    for f in fixes[31:]:
        f["t"] += 1000
    an = GpsAnalyzer()
    states, _ = run(an, fixes[:31])
    assert states[-1].accepted is False
    assert haversine_m(states[-1].lat, states[-1].lon, *ll(30, 0)) < 20
    # a persistent relocation (e.g. after a tunnel) re-initialises the filter
    t = fixes[40]["t"]
    for k in range(4):
        st, _ = an.add_fix({"lat": ll(2000, 0)[0], "lon": ll(2000, 0)[1], "accuracy": 5, "t": t + 100000 + k * 1000})
    assert haversine_m(st.lat, st.lon, *ll(2000, 0)) < 15


def test_zone_enter_exit_dwell_with_debounce():
    zone = Zone(1, "Vault", [ll(100, -40), ll(180, -40), ll(180, 40), ll(100, 40)], mode="inside", dwell_seconds=20)
    an = GpsAnalyzer()
    an.set_zones([zone])
    fixes = gps_track(LAT0, LON0, [(0, 0), (140, 0)], speed=1.4, noise_m=3, seed=3)
    fixes += gps_track(LAT0, LON0, [(140, 0), (141, 0)], speed=0.03, noise_m=2, seed=4, t0=fixes[-1]["t"] / 1000 + 1)
    fixes += gps_track(LAT0, LON0, [(141, 0), (300, 0)], speed=1.4, noise_m=3, seed=5, t0=fixes[-1]["t"] / 1000 + 1)
    _, evs = run(an, fixes)
    types = [e.type for e in evs if e.category == "geofence"]
    assert types.count("enter") == 1 and types.count("exit") == 1, types
    assert "dwell" in types and types.count("breach") == 1  # inside-mode alerts on entering only


def test_circle_zone_exit_alert():
    an = GpsAnalyzer()
    an.set_zones([Zone(2, "Campus", None, [LAT0, LON0], 80, mode="outside")])
    _, evs = run(an, gps_track(LAT0, LON0, [(0, 0), (200, 0)], speed=1.5, noise_m=3, seed=6))
    assert [e.type for e in evs if e.category == "geofence"] == ["exit", "breach"]


def test_loitering():
    an = GpsAnalyzer(GpsConfig(loiter_seconds=120))
    fixes = gps_track(LAT0, LON0, [(0, 0), (3, 3)], speed=0.02, noise_m=5, seed=7)  # ~200 s nearly still
    _, evs = run(an, fixes)
    assert [e.type for e in evs] == ["loitering"]
    an2 = GpsAnalyzer(GpsConfig(loiter_seconds=120))
    _, evs = run(an2, gps_track(LAT0, LON0, [(0, 0), (400, 0)], speed=1.4, noise_m=5, seed=8))
    assert not evs


def test_route_deviation_and_rejoin():
    an = GpsAnalyzer()
    an.set_route(Route(1, "Perimeter", [ll(0, 0), ll(400, 0)], corridor_m=25))
    path = [(0, 0), (150, 0), (180, 80), (220, 80), (250, 0), (400, 0)]
    _, evs = run(an, gps_track(LAT0, LON0, path, speed=1.5, noise_m=4, seed=9))
    assert [e.type for e in evs] == ["route_deviation", "route_rejoined"]


def test_gps_lost_and_speeding():
    an = GpsAnalyzer(GpsConfig(speed_limit_mps=5))
    fixes = gps_track(LAT0, LON0, [(0, 0), (600, 0)], speed=8, noise_m=3, seed=10)
    _, evs = run(an, fixes)
    assert [e.type for e in evs] == ["speeding"]
    last = fixes[-1]["t"] / 1000
    assert an.tick(last + 30) == []
    assert [e.type for e in an.tick(last + 61)] == ["gps_lost"]
    assert an.tick(last + 120) == []


def test_bad_input_ignored():
    an = GpsAnalyzer()
    assert an.add_fix({"lat": "x"}) == (None, [])
    assert an.add_fix({"lat": 0, "lon": 0, "t": 1})[0] is None
    assert an.add_fix({"lat": 95, "lon": 0, "t": 1})[0] is None
    assert not math.isnan(an.add_fix({"lat": LAT0, "lon": LON0, "accuracy": None, "t": 1000})[0].lat)


def test_indoor_drift_held_when_wearer_is_still():
    """Indoor GPS random-walks ~30 m around a seated person; the IMU still-hint keeps the dot put."""
    rng = np.random.default_rng(11)
    zone = Zone(9, "Office", [ll(-20, -20), ll(20, -20), ll(20, 20), ll(-20, 20)], mode="outside")
    fixes, off = [], np.zeros(2)
    for k in range(300):
        off = 0.95 * off + rng.normal(0, 4, 2)  # correlated multipath drift
        fixes.append({"lat": ll(*off)[0], "lon": ll(*off)[1], "accuracy": 25, "t": k * 1000})
    raw_far = max(math.hypot(*F.to_xy(f["lat"], f["lon"])) for f in fixes)

    def run_with(hint):
        an = GpsAnalyzer()
        an.set_zones([zone])
        evs, dist = [], []
        for f in fixes:
            now = f["t"] / 1000
            if hint:
                an.set_still(True, now)
            st, e = an.add_fix(f, now)
            evs += e
            dist.append(math.hypot(*F.to_xy(st.lat, st.lon)))
        return evs, max(dist[5:]), an

    evs, far, an = run_with(True)
    assert raw_far > 25 and far < 10 and not evs and an.state.speed == 0 and an.odometer_m == 0
    evs_nohint, far_nohint, _ = run_with(False)
    assert far_nohint > far


def test_still_hint_ignored_when_doppler_says_driving():
    an = GpsAnalyzer()
    fixes = gps_track(LAT0, LON0, [(0, 0), (500, 0)], speed=10, noise_m=3, seed=12)
    for f in fixes:
        an.set_still(True, f["t"] / 1000)
        st, _ = an.add_fix(f, f["t"] / 1000)
    assert haversine_m(st.lat, st.lon, *ll(500, 0)) < 40 and st.speed > 5


def _wifi_then_gps(an, still, rng, coarse_acc=40, bias=(300, 0), n_coarse=30, n_gps=90, mix_every=5):
    """Phone indoors: network / Wi-Fi fixes biased by a few hundred metres first, then a real GPS
    lock, with coarse fixes still mixed in now and then. Returns the error (m) after each GPS-phase fix."""
    t, errs = 0, []

    def fix(x, y, acc):
        la, lo = ll(x, y)
        return {"lat": la, "lon": lo, "accuracy": acc, "t": t * 1000}

    for _ in range(n_coarse):
        t += 1
        if still:
            an.set_still(True, t)
        an.add_fix(fix(bias[0] + rng.normal(0, 15), bias[1] + rng.normal(0, 15), coarse_acc), t)
    for k in range(n_gps):
        t += 1
        if still:
            an.set_still(True, t)
        coarse = mix_every and k % mix_every == mix_every - 1
        f = fix(bias[0] + rng.normal(0, 15), bias[1] + rng.normal(0, 15), coarse_acc) if coarse else \
            fix(rng.normal(0, 4), rng.normal(0, 4), 6)
        st, _ = an.add_fix(f, t)
        errs.append(math.hypot(*F.to_xy(st.lat, st.lon)))
    return errs, st


def test_still_phone_leaves_first_wifi_fix_when_gps_locks():
    """Regression: a phone on a desk (or a camera phone, which is always 'still') stayed ~300 m off
    on its first Wi-Fi position forever, because re-initialisation was blocked while still."""
    for acc in (40, 120):
        errs, st = _wifi_then_gps(GpsAnalyzer(), True, np.random.default_rng(3), coarse_acc=acc)
        assert max(errs[10:]) < 15, (acc, max(errs[10:]))
        assert st.accuracy <= 40


def test_mixed_network_fixes_do_not_pull_a_moving_track():
    errs, _ = _wifi_then_gps(GpsAnalyzer(), False, np.random.default_rng(4), coarse_acc=120)
    assert max(errs[10:]) < 15
    errs, _ = _wifi_then_gps(GpsAnalyzer(), False, np.random.default_rng(5), coarse_acc=40, mix_every=2)
    assert max(errs[10:]) < 15


def test_falls_back_to_network_fixes_when_gps_is_gone():
    an = GpsAnalyzer()
    _wifi_then_gps(an, False, np.random.default_rng(6), n_coarse=0, mix_every=0)  # GPS at (0, 0)
    t0 = an.last_fix_t
    for k in range(1, 61):  # walked into a building: only Wi-Fi fixes 200 m away from now on
        la, lo = ll(200, 0)
        st, _ = an.add_fix({"lat": la, "lon": lo, "accuracy": 60, "t": (t0 + k) * 1000}, t0 + k)
    assert haversine_m(st.lat, st.lon, *ll(200, 0)) < 30
