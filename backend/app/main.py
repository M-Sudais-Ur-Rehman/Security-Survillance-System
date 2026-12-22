"""FastAPI entry point.

Run (from backend/):
  uvicorn app.main:app --host 0.0.0.0 --port 8000 --ssl-keyfile ../certs/key.pem --ssl-certfile ../certs/cert.pem
"""
import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import audit, notify  # noqa: F401  (registers audit_log / user_notify tables)
from .api import actions, auth, cases, devices, events, identities, persons, recordings, reports, sensors
from .config import settings
from .db import Base, SessionLocal, engine, ensure_columns
from .models import User
from .security import hash_password
from .ws import dashboard, sensor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

ROOT = Path(__file__).resolve().parents[2]
SENSOR_DIR = ROOT / "sensor-client"
DASHBOARD_DIST = ROOT / "dashboard" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    ensure_columns()
    with SessionLocal() as db:
        if not db.scalar(select(User).limit(1)):
            db.add(User(username=settings.admin_username, password_hash=hash_password(settings.admin_password), role="admin"))
            db.commit()
            log.warning("Created first admin user '%s'. Change the password!", settings.admin_username)
    n = persons.reload_gallery()
    log.info("Face gallery loaded: %d embeddings", n)
    from .ml.learning.trainer import auto_retrain_loop
    from .services.pipeline import manager
    retrain_task = asyncio.create_task(auto_retrain_loop())
    from .services import identities as identity_service
    n = identity_service.load()
    log.info("Person identities loaded: %d", n)
    identity_task = asyncio.create_task(identity_service.identity_loop())
    n = await manager.start_pulled_sources()
    log.info("Started %d USB/RTSP/HTTP/file cameras", n)
    yield
    retrain_task.cancel()
    identity_task.cancel()
    try:
        identity_service.flush()
    except Exception:
        log.exception("could not save identities")
    for device_id in list(manager.pipelines):
        manager.remove(device_id)


app = FastAPI(title="Security Surveillance System", version="0.1.0", lifespan=lifespan)
app.add_middleware(audit.AuditMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins.split(","), allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

for r in (actions.router, auth.router, cases.router, devices.info_router, devices.router, events.router, identities.router,
          persons.router,
          recordings.router, reports.router, sensors.router, sensor.router, dashboard.router):
    app.include_router(r)


@app.get("/api/health")
def health():
    from .ml.face import get_face_recognizer, onnx_providers
    from .ml.learning.registry import TASKS, get_registry
    from .ml.pose_tracker import YOLO, describe_backend
    from .services.pipeline import manager
    rec = get_face_recognizer()
    return {"ok": True, "ml_enabled": settings.ml_enabled, "yolo_installed": YOLO is not None,
            "pose_model": settings.pose_model, "tracker": settings.tracker, "pose": describe_backend(),
            "inference_device": settings.inference_device, "onnx_providers": onnx_providers(),
            "face_models": rec.available, "face_model": rec.model_name, "face_threshold": rec.threshold,
            "active_models": {t: get_registry(t).active_version() for t in TASKS},
            "cameras": {str(p.device_id): p.stats.state() for p in manager.pipelines.values()}}


# Phone sensor page (same origin as the WebSocket, so one certificate covers both)
app.mount("/sensor", StaticFiles(directory=SENSOR_DIR, html=True), name="sensor")

class SPAStaticFiles(StaticFiles):
    """Serve index.html for unknown paths so React Router deep links (/map, /alerts) work on reload.

    index.html is never cached (it names the current build's files); /assets/* files carry a content hash in
    their name, so they are cached for good, and a missing one is a real 404. Serving index.html in its place
    made an old cached page fail with "Failed to fetch dynamically imported module" after an update
    (2026-12-22: Settings and Rules pages)."""
    async def get_response(self, path, scope):
        p = path.replace("\\", "/")  # Starlette normalises the path with the OS separator (backslash on Windows)
        try:
            resp = await super().get_response(path, scope)
        except StarletteHTTPException as e:
            # Unknown API paths must stay JSON 404s so clients can detect missing endpoints
            if e.status_code == 404 and not p.startswith(("api/", "ws/", "assets/")):
                resp = await super().get_response("index.html", scope)
                resp.headers["Cache-Control"] = "no-cache"
                return resp
            raise
        if p.startswith("assets/"):
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif p in ("", ".", "index.html") or p.endswith(".html"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp


# Built dashboard (npm run build) served at / for a single-port demo; in dev use Vite on :5173
if DASHBOARD_DIST.exists():
    app.mount("/", SPAStaticFiles(directory=DASHBOARD_DIST, html=True), name="dashboard")
else:
    @app.get("/")
    def root():
        return RedirectResponse("/docs")
