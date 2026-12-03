"""Integration of the sensor (#2) and camera (#5) device models: one `kind` column for both."""
import asyncio

from app.db import SessionLocal
from app.models import PULLED_KINDS, PUSHED_KINDS, Device, is_pulled


def test_kind_split():
    assert not set(PUSHED_KINDS) & set(PULLED_KINDS)
    assert is_pulled("rtsp") and is_pulled("file") and not is_pulled("esp32") and not is_pulled(None)


def test_esp32_wearable_is_never_opened_as_a_camera():
    from app.db import Base, engine
    from app.services.pipeline import manager
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        db.add(Device(name="esp", token="esp32-tok-x", kind="esp32", role="wearable", source="0"))
        db.commit()
    started = asyncio.run(manager.start_pulled_sources())
    assert started == 0
    with SessionLocal() as db:
        db.delete(db.query(Device).filter_by(token="esp32-tok-x").one())
        db.commit()


def test_sensor_patch_cannot_turn_a_camera_into_a_wearable():
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:
        tok = c.post("/api/auth/login", data={"username": "admin", "password": "admin123"}).json()["access_token"]
        c.headers["Authorization"] = f"Bearer {tok}"
        cam = c.post("/api/devices", json={"name": "Gate", "kind": "rtsp", "source": "rtsp://127.0.0.1:1/none"})
        assert cam.status_code == 200, cam.text
        cid = cam.json()["id"]
        assert c.patch(f"/api/sensors/devices/{cid}", json={"kind": "esp32"}).status_code == 422
        phone = c.post("/api/devices", json={"name": "Band"}).json()
        r = c.patch(f"/api/sensors/devices/{phone['id']}", json={"kind": "esp32", "role": "wearable"})
        assert r.status_code == 200 and r.json()["kind"] == "esp32"
        c.delete(f"/api/devices/{cid}")
