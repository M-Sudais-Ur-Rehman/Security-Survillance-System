from sqlalchemy import create_engine, inspect, text

from app.db import Base
from app.migrate import add_missing_columns


def test_old_database_gets_new_columns(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with eng.begin() as c:  # devices table as created by the skeleton (PR #1)
        c.execute(text("CREATE TABLE devices (id INTEGER PRIMARY KEY, name VARCHAR(64), token VARCHAR(64), "
                       "last_seen DATETIME, last_lat FLOAT, last_lon FLOAT, created_at DATETIME)"))
        c.execute(text("INSERT INTO devices (name, token) VALUES ('old phone', 'abc')"))
    Base.metadata.create_all(eng)
    added = add_missing_columns(eng)
    assert {"devices.role", "devices.person_id", "devices.route_id"} <= set(added)
    cols = {c["name"] for c in inspect(eng).get_columns("devices")}
    assert {"role", "kind", "battery"} <= cols
    with eng.connect() as c:
        assert c.execute(text("SELECT role, kind FROM devices")).one() == ("both", "phone")
    assert add_missing_columns(eng) == []
