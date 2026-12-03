"""Per-user alert notifications outside the dashboard: e-mail (SMTP), Telegram bot and generic webhook.

Each user configures their own channels on the Settings page (GET/PUT /api/me/notifications). When an alert
fires, EventService calls dispatch(); delivery runs in a worker thread so detection is never slowed down.

SMTP server settings are server-wide and come from the environment / backend/.env:
  SMTP_HOST, SMTP_PORT (587), SMTP_USER, SMTP_PASSWORD, SMTP_FROM, SMTP_TLS (true)
  PUBLIC_URL (optional, e.g. https://192.168.1.20:8000) for "open in dashboard" links.
"""
import asyncio
import json
import logging
import smtplib
import ssl
import threading
import time
import urllib.parse
import urllib.request
import uuid
from email.message import EmailMessage
from pathlib import Path

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import JSON, Boolean, ForeignKey, Integer, String, select
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base, SessionLocal

log = logging.getLogger(__name__)
SEV_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class NotifySettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    smtp_tls: bool = True
    public_url: str = ""


cfg = NotifySettings()


class UserNotify(Base):
    __tablename__ = "user_notify"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True, index=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    min_severity: Mapped[str] = mapped_column(String(8), default="high")
    categories: Mapped[list] = mapped_column(JSON, default=list)  # empty = all
    cooldown_s: Mapped[int] = mapped_column(Integer, default=60)
    email: Mapped[str] = mapped_column(String(128), default="")
    telegram_bot_token: Mapped[str] = mapped_column(String(128), default="")
    telegram_chat_id: Mapped[str] = mapped_column(String(64), default="")
    webhook_url: Mapped[str] = mapped_column(String(256), default="")
    include_snapshot: Mapped[bool] = mapped_column(Boolean, default=True)
    ui: Mapped[dict] = mapped_column(JSON, default=dict)  # dashboard prefs (sound etc.) synced across browsers


class NotifyIn(BaseModel):
    enabled: bool = False
    min_severity: str = "high"
    categories: list[str] = []
    cooldown_s: int = 60
    email: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    webhook_url: str = ""
    include_snapshot: bool = True
    ui: dict = {}


def to_dict(n: UserNotify | None) -> dict:
    if n is None:
        return NotifyIn().model_dump() | {"smtp_configured": bool(cfg.smtp_host)}
    d = {k: getattr(n, k) for k in NotifyIn.model_fields}
    # never send the bot token back in full
    if d["telegram_bot_token"]:
        d["telegram_bot_token"] = "•••" + d["telegram_bot_token"][-4:]
    return d | {"smtp_configured": bool(cfg.smtp_host)}


# ---------------- delivery ----------------
def _http_post(url: str, data: bytes, content_type: str, timeout: float = 10) -> int:
    req = urllib.request.Request(url, data=data, headers={"Content-Type": content_type, "User-Agent": "sentinel-notify/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (URL is operator-configured)
        return r.status


def _multipart(fields: dict, file_field: str, filename: str, payload: bytes) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
                 f'Content-Type: image/jpeg\r\n\r\n'.encode() + payload + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def send_telegram(token: str, chat_id: str, text: str, jpeg: bytes | None) -> None:
    base = f"https://api.telegram.org/bot{token}"
    if jpeg:
        body, ct = _multipart({"chat_id": chat_id, "caption": text[:1000], "parse_mode": "HTML"}, "photo", "snapshot.jpg", jpeg)
        _http_post(f"{base}/sendPhoto", body, ct)
    else:
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": text, "parse_mode": "HTML"}).encode()
        _http_post(f"{base}/sendMessage", data, "application/x-www-form-urlencoded")


def send_email(to: str, subject: str, text: str, jpeg: bytes | None) -> None:
    if not cfg.smtp_host:
        raise RuntimeError("SMTP is not configured on the server (SMTP_HOST in backend/.env)")
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, cfg.smtp_from or cfg.smtp_user, to
    msg.set_content(text)
    if jpeg:
        msg.add_attachment(jpeg, maintype="image", subtype="jpeg", filename="snapshot.jpg")
    with smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=15) as s:
        if cfg.smtp_tls:
            s.starttls(context=ssl.create_default_context())
        if cfg.smtp_user:
            s.login(cfg.smtp_user, cfg.smtp_password)
        s.send_message(msg)


def send_webhook(url: str, event: dict) -> None:
    _http_post(url, json.dumps({"source": "sentinel", "event": event}, default=str).encode(), "application/json")


def _format(event: dict, device_name: str) -> tuple[str, str, str]:
    t = event.get("event_type") or event.get("type", "")
    title = t.replace("_", " ").title()
    name = (event.get("data") or {}).get("name")
    subject = f"[{event.get('severity', '').upper()}] {title}{' · ' + name if name else ''} on {device_name}"
    lines = [subject, f"Category: {event.get('category')}", f"Time: {event.get('ts')}"]
    if event.get("confidence") is not None:
        lines.append(f"Confidence: {round(event['confidence'] * 100)}%")
    if event.get("lat") is not None:
        lines.append(f"Location: https://maps.google.com/?q={event['lat']},{event['lon']}")
    if event.get("rule"):
        lines.append(f"Rule: {event['rule']}")
    if cfg.public_url:
        lines.append(f"Open: {cfg.public_url.rstrip('/')}/alerts?event={event.get('id')}")
    text = "\n".join(lines)
    html = f"<b>{subject}</b>\n" + "\n".join(lines[1:])
    return subject, text, html


def deliver(n: dict, event: dict, device_name: str, jpeg: bytes | None) -> dict:
    """Send to every configured channel of one user. Returns {channel: "ok" | error}."""
    subject, text, html = _format(event, device_name)
    snap = jpeg if n.get("include_snapshot") else None
    channels = []
    if n.get("telegram_bot_token") and n.get("telegram_chat_id"):
        channels.append(("telegram", lambda: send_telegram(n["telegram_bot_token"], n["telegram_chat_id"], html, snap)))
    if n.get("email"):
        channels.append(("email", lambda: send_email(n["email"], subject, text, snap)))
    if n.get("webhook_url"):
        channels.append(("webhook", lambda: send_webhook(n["webhook_url"], event)))
    out = {}
    for ch, fn in channels:
        try:
            fn()
            out[ch] = "ok"
        except Exception as e:  # report per channel; never raise into the pipeline
            out[ch] = str(e)[:200]
            log.warning("notify %s failed: %s", ch, e)
    return out


_last: dict[tuple[int, str], float] = {}
_lock = threading.Lock()


def _dispatch_sync(event: dict, snapshot_path: str | None) -> None:
    from .models import Device, User
    with SessionLocal() as db:
        rows = db.execute(select(UserNotify, User).join(User, User.id == UserNotify.user_id)
                          .where(UserNotify.enabled.is_(True), User.is_active.is_(True))).all()
        dev = db.get(Device, event.get("device_id")) if event.get("device_id") else None
        device_name = dev.name if dev else f"device {event.get('device_id')}"
    if not rows:
        return
    jpeg = Path(snapshot_path).read_bytes() if snapshot_path and Path(snapshot_path).exists() else None
    key_type = f"{event.get('device_id')}:{event.get('category')}:{event.get('event_type')}"
    now = time.time()
    for n, _user in rows:
        if SEV_RANK.get(event.get("severity", "low"), 0) < SEV_RANK.get(n.min_severity, 2):
            continue
        if n.categories and event.get("category") not in n.categories:
            continue
        with _lock:
            k = (n.user_id, key_type)
            if now - _last.get(k, 0) < n.cooldown_s:
                continue
            _last[k] = now
        deliver({c: getattr(n, c) for c in NotifyIn.model_fields}, event, device_name, jpeg)


def dispatch(event: dict, snapshot_path: str | None = None) -> None:
    """Fire-and-forget from async code."""
    try:
        asyncio.get_running_loop().run_in_executor(None, _dispatch_sync, event, snapshot_path)
    except RuntimeError:
        threading.Thread(target=_dispatch_sync, args=(event, snapshot_path), daemon=True).start()
