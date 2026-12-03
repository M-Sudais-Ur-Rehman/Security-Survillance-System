"""End-to-end: a simulated wearable phone streams over the real WebSocket into the FastAPI app."""
import time

import pytest
from fastapi.testclient import TestClient

from app.db import SessionLocal
from app.main import app
from app.models import Person
from app.ml.geofence import LocalFrame
from app.sim.imu_synth import ImuSynth, gps_track

LAT0, LON0 = 33.6844, 73.0479


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        tok = c.post("/api/auth/login", data={"username": "admin", "password": "admin123"}).json()["access_token"]
        c.headers["Authorization"] = f"Bearer {tok}"
        c.jwt = tok
        yield c


def receive_until(ws, pred, limit=400):
    for _ in range(limit):
        msg = ws.receive_json()
        if pred(msg):
            return msg
    raise AssertionError("message not received")


def send_imu(ws, samples, batch=12):
    for i in range(0, len(samples), batch):
        ws.send_json({"type": "imu", "samples": samples[i:i + batch]})


def test_wearable_fall_flow(client):
    dev = client.post("/api/devices", json={"name": "Wearable 1"}).json()
    with SessionLocal() as db:  # enrolling via the API needs face models; insert directly
        p = Person(name="Ali", category="staff")
        db.add(p)
        db.commit()
        pid = p.id
    r = client.patch(f"/api/sensors/devices/{dev['id']}", json={"role": "wearable", "person_id": pid})
    assert r.status_code == 200 and r.json()["role"] == "wearable"

    with client.websocket_connect(f"/ws/dashboard?token={client.jwt}") as dash, \
            client.websocket_connect(f"/ws/sensor?token={dev['token']}") as phone:
        assert phone.receive_json()["type"] == "config"
        phone.send_json({"type": "hello", "role": "wearable", "kind": "simulator"})
        s = ImuSynth(seed=2)
        s.t = time.time() - 30  # device clock roughly in sync
        send_imu(phone, s.generate("standing", 3) + s.generate("walking", 8))
        imu = receive_until(dash, lambda m: m["type"] == "imu" and m.get("activity") == "walking" and m["steps"] > 3)
        assert imu["device_id"] == dev["id"] and imu["role"] == "wearable"

        send_imu(phone, s.generate("fall", 1))
        alert = receive_until(dash, lambda m: m["type"] == "alert")
        ev = alert["event"]
        assert (ev["category"], ev["event_type"], ev["severity"]) == ("imu", "fall", "critical")
        assert ev["person_id"] == pid and ev["data"]["orientation_change_deg"] > 40
        check = receive_until(phone, lambda m: m["type"] == "fall_check")
        assert check["event_id"] == ev["id"] and check["seconds"] == 30
        receive_until(dash, lambda m: m["type"] == "fall_check")

        phone.send_json({"type": "fall_ok", "event_id": ev["id"]})
        res = receive_until(dash, lambda m: m["type"] == "fall_check_result")
        assert res["ok"] is True

        phone.send_json({"type": "sos"})
        sos = receive_until(dash, lambda m: m["type"] == "alert" and m["event"]["event_type"] == "sos")
        assert sos["event"]["severity"] == "critical"

        # labelled data recording from the wearable page
        phone.send_json({"type": "label", "label": "walking"})
        assert receive_until(phone, lambda m: m["type"] == "label_ack")["ok"]
        send_imu(phone, s.generate("walking", 6))
        phone.send_json({"type": "label", "label": None})
        ack = receive_until(phone, lambda m: m["type"] == "label_ack" and "saved" in m)
        assert ack["ok"] and ack["seconds"] > 5

        state = client.get(f"/api/sensors/{dev['id']}/state").json()
        assert state["role"] == "wearable" and state["imu_live"]
        fb = client.post(f"/api/sensors/feedback/{ev['id']}", json={"correct": True})
        assert fb.status_code == 200 and fb.json()["label"] == "fall"

    events = client.get("/api/events", params={"device_id": dev["id"]}).json()
    types = {e["type"] for e in events}
    assert {"fall", "fall_cancelled", "sos"} <= types
    ds = client.get("/api/sensors/dataset").json()
    assert {t["label"] for t in ds["totals"]} >= {"walking", "fall"}


def test_gps_geofence_route_flow(client):
    f = LocalFrame(LAT0, LON0)
    ll = lambda x, y: list(f.to_latlon(x, y))  # noqa: E731
    gf = client.post("/api/geofences", json={"name": "Server room", "center": ll(150, 0), "radius_m": 30,
                                             "mode": "inside"}).json()
    assert gf["radius_m"] == 30
    route = client.post("/api/routes", json={"name": "Patrol", "polyline": [ll(0, 0), ll(400, 0)], "corridor_m": 20}).json()
    dev = client.post("/api/devices", json={"name": "Guard phone"}).json()
    client.patch(f"/api/sensors/devices/{dev['id']}", json={"route_id": route["id"]})

    with client.websocket_connect(f"/ws/dashboard?token={client.jwt}") as dash, \
            client.websocket_connect(f"/ws/sensor?token={dev['token']}") as phone:
        phone.receive_json()
        phone.send_json({"type": "hello", "role": "both"})
        fixes = gps_track(LAT0, LON0, [(0, 0), (150, 0), (200, 90), (260, 90)], speed=2.0, noise_m=3, seed=1,
                          t0=time.time())
        for fx in fixes:
            phone.send_json({"type": "gps", **fx})
        gps = receive_until(dash, lambda m: m["type"] == "gps")
        assert {"lat", "lon", "raw_lat", "speed", "moving", "zones"} <= set(gps)
        seen = set()
        for _ in range(600):
            m = dash.receive_json()
            if m["type"] in ("alert", "event"):
                seen.add(m["event"]["event_type"])
            if {"enter", "breach", "route_deviation"} <= seen:
                break
        assert {"enter", "breach", "route_deviation"} <= seen, seen
    trail = client.get(f"/api/sensors/{dev['id']}/track").json()
    assert isinstance(trail, list)
    assert client.get("/api/sensors/models").json()["har"]["backend"] in ("heuristic", "onnx")


def test_background_tab_and_signal_loss(client, monkeypatch):
    import app.services.wearable as wearable
    monkeypatch.setattr(wearable, "IMU_LOSS_S", 1.0)
    dev = client.post("/api/devices", json={"name": "Pocket phone"}).json()
    with client.websocket_connect(f"/ws/dashboard?token={client.jwt}") as dash, \
            client.websocket_connect(f"/ws/sensor?token={dev['token']}") as phone:
        phone.receive_json()
        phone.send_json({"type": "hello", "role": "wearable"})
        s = ImuSynth(seed=4)
        s.t = time.time() - 5
        send_imu(phone, s.generate("standing", 4))
        # visibility first: with IMU_LOSS_S=1 a slow dashboard read must not let the loss fire before it
        phone.send_json({"type": "visibility", "state": "hidden"})
        phone.send_json({"type": "sensor_error", "sensor": "gps", "error": "permission denied"})
        receive_until(dash, lambda m: m["type"] == "wearable_status" and m.get("visibility") == "hidden")
        err = receive_until(dash, lambda m: m["type"] == "wearable_status" and "errors" in m)
        assert err["errors"] == {"gps": "permission denied"}
        # (filter by device: wearables from earlier tests stay in their reconnect grace period and may also time out)
        lost = receive_until(dash, lambda m: m["type"] in ("alert", "event") and m["event"]["device_id"] == dev["id"]
                             and m["event"]["event_type"] == "wearable_signal_lost", limit=50)
        assert lost["event"]["data"]["reason"] == "app in background or screen locked"
        send_imu(phone, s.generate("standing", 1))
        back = receive_until(dash, lambda m: m["type"] == "wearable_status" and m.get("imu_live") is True)
        assert back["device_id"] == dev["id"]
