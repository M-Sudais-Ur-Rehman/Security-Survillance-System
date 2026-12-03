"""Additive schema migration (kept for compatibility: the implementation lives in app.db.ensure_columns)."""
from sqlalchemy.engine import Engine

from . import models  # noqa: F401  (register every table on Base.metadata)
from .db import ensure_columns


def add_missing_columns(engine: Engine | None = None) -> list[str]:
    return ensure_columns(engine)
