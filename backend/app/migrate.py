"""Minimal additive schema migration for SQLite/Postgres.

`Base.metadata.create_all` creates missing tables but never alters existing ones, so a database
created by an older version would miss new columns. On start-up we add any missing *nullable or
defaulted* columns with ALTER TABLE ... ADD COLUMN. Destructive changes are never made; for
those, use a proper migration tool (Alembic) or delete data/surveillance.db in development.
"""
import logging

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from . import models  # noqa: F401  (register every table on Base.metadata)
from .db import Base

log = logging.getLogger(__name__)


def add_missing_columns(engine: Engine) -> list[str]:
    insp = inspect(engine)
    added: list[str] = []
    tables = set(insp.get_table_names())
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in tables:
                continue
            have = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name in have:
                    continue
                ddl_type = col.type.compile(dialect=engine.dialect)
                default = ""
                if col.default is not None and getattr(col.default, "is_scalar", False):
                    v = col.default.arg
                    default = f" DEFAULT {int(v) if isinstance(v, bool) else repr(v) if isinstance(v, str) else v}"
                conn.execute(text(f'ALTER TABLE {table.name} ADD COLUMN "{col.name}" {ddl_type}{default}'))
                added.append(f"{table.name}.{col.name}")
    if added:
        log.warning("Schema upgraded, added columns: %s", ", ".join(added))
    return added
