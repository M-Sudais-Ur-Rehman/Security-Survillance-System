"""Audit trail: who changed what, and when (logins, acknowledgements, config edits, deletions).

Every non-GET /api request is recorded by AuditMiddleware; logins are recorded explicitly in api/auth.py
because the username lives in the form body. Admins read it at GET /api/audit.
"""
import asyncio
import logging
import re
from datetime import datetime, timezone

import jwt
from sqlalchemy import DateTime, Integer, String, select
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base, SessionLocal
from .security import decode_token

log = logging.getLogger(__name__)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    username: Mapped[str | None] = mapped_column(String(64), nullable=True)
    action: Mapped[str] = mapped_column(String(48), index=True)   # e.g. event.ack, device.create, auth.login
    method: Mapped[str] = mapped_column(String(8))
    path: Mapped[str] = mapped_column(String(256))
    status: Mapped[int] = mapped_column(Integer)
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    detail: Mapped[str | None] = mapped_column(String(512), nullable=True)


# (method, path regex) -> readable action name. Unknown routes fall back to "<method> <resource>".
ACTIONS: list[tuple[str, str, str]] = [
    ("POST", r"^/api/events/\d+/ack$", "event.ack"),
    ("POST", r"^/api/events/\d+/feedback$", "event.feedback"),
    ("POST", r"^/api/sensors/feedback/\d+$", "event.feedback"),
    ("POST", r"^/api/devices$", "device.create"),
    ("DELETE", r"^/api/devices/\d+$", "device.delete"),
    ("PATCH", r"^/api/sensors/devices/\d+$", "device.update"),
    ("POST", r"^/api/persons$", "person.enrol"),
    ("DELETE", r"^/api/persons/\d+$", "person.delete"),
    ("PATCH", r"^/api/identities/\d+$", "identity.update"),
    ("DELETE", r"^/api/identities/\d+$", "identity.delete"),
    ("POST", r"^/api/identities/merge$", "identity.merge"),
    ("POST", r"^/api/identities/\d+/split$", "identity.split"),
    ("POST", r"^/api/identities/\d+/enroll$", "identity.enrol"),
    ("POST", r"^/api/identities/conflicts/\d+/resolve$", "identity.conflict"),
    ("POST", r"^/api/rules$", "rule.create"),
    ("PATCH", r"^/api/rules/\d+$", "rule.update"),
    ("DELETE", r"^/api/rules/\d+$", "rule.delete"),
    ("POST", r"^/api/geofences$", "geofence.create"),
    ("DELETE", r"^/api/geofences/\d+$", "geofence.delete"),
    ("POST", r"^/api/routes$", "route.create"),
    ("PUT", r"^/api/routes/\d+$", "route.update"),
    ("DELETE", r"^/api/routes/\d+$", "route.delete"),
    ("DELETE", r"^/api/recordings/\d+$", "recording.delete"),
    ("POST", r"^/api/auth/users$", "user.create"),
    ("PATCH", r"^/api/auth/users/\d+$", "user.update"),
    ("POST", r"^/api/auth/me/password$", "user.password"),
    ("POST", r"^/api/actions/[a-z]+/retrain$", "model.retrain"),
    ("POST", r"^/api/actions/[a-z]+/models/\d+/activate$", "model.activate"),
    ("POST", r"^/api/actions/record$", "dataset.record"),
    ("POST", r"^/api/sensors/\d+/label$", "dataset.label"),
]
_COMPILED = [(m, re.compile(p), a) for m, p, a in ACTIONS]


def action_for(method: str, path: str) -> str:
    for m, rx, a in _COMPILED:
        if m == method and rx.match(path):
            return a
    parts = [p for p in path.split("/") if p and not p.isdigit()]
    return f"{method.lower()} {'/'.join(parts[1:3])}"[:48]


def record(action: str, *, user_id: int | None = None, username: str | None = None, method: str = "-",
           path: str = "-", status: int = 200, ip: str | None = None, detail: str | None = None) -> None:
    try:
        with SessionLocal() as db:
            db.add(AuditLog(user_id=user_id, username=username, action=action, method=method, path=path[:256],
                            status=status, ip=ip, detail=(detail or None) and detail[:512]))
            db.commit()
    except Exception:  # auditing must never break the request
        log.exception("audit write failed")


class AuditMiddleware:
    """Pure ASGI middleware (doesn't buffer streaming responses such as video)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH", "DELETE") \
                or not scope["path"].startswith("/api/") or scope["path"] == "/api/auth/login":
            return await self.app(scope, receive, send)
        status = {"code": 500}

        async def send_wrapper(msg):
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]
            await send(msg)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            headers = dict(scope.get("headers") or [])
            auth = headers.get(b"authorization", b"").decode(errors="ignore")
            client = scope.get("client")
            await asyncio.to_thread(_record_request, scope["method"], scope["path"], status["code"], auth,
                                    client[0] if client else None)


def _record_request(method: str, path: str, status: int, auth: str, ip: str | None) -> None:
    uid, uname = None, None
    if auth.lower().startswith("bearer "):
        try:
            uid = int(decode_token(auth[7:])["sub"])
        except (jwt.PyJWTError, KeyError, ValueError):
            pass
    if uid is not None:
        from .models import User
        with SessionLocal() as db:
            u = db.get(User, uid)
            uname = u.username if u else None
    record(action_for(method, path), user_id=uid, username=uname, method=method, path=path, status=status, ip=ip)


def query(db, *, user: str | None = None, action: str | None = None, since: datetime | None = None,
          until: datetime | None = None, limit: int = 500) -> list[AuditLog]:
    q = select(AuditLog)
    if user:
        q = q.where(AuditLog.username == user)
    if action:
        q = q.where(AuditLog.action.startswith(action))
    if since:
        q = q.where(AuditLog.ts >= since)
    if until:
        q = q.where(AuditLog.ts <= until)
    return list(db.scalars(q.order_by(AuditLog.ts.desc()).limit(min(limit, 5000))))
