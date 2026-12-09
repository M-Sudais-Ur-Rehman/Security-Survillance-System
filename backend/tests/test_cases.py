"""Alert case workflow: assign, escalate, notes, resolve/reopen, bulk, timeline, reports."""
from fastapi.testclient import TestClient

from app.db import SessionLocal
from app.main import app
from app.models import Event


def _login(c, u="admin", p="admin123"):
    r = c.post("/api/auth/login", data={"username": u, "password": p})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def _alert(sev="medium"):
    with SessionLocal() as db:
        ev = Event(category="action", type="fighting", severity=sev, alert=True, data={})
        db.add(ev)
        db.commit()
        return ev.id


def test_case_lifecycle_and_bulk():
    with TestClient(app) as c:
        h = _login(c)
        me = c.get("/api/auth/me", headers=h).json()
        directory = c.get("/api/users/directory", headers=h).json()
        assert any(u["id"] == me["id"] for u in directory)

        eid = _alert()
        r = c.post(f"/api/events/{eid}/assign", json={"user_id": me["id"]}, headers=h).json()
        assert r["assigned_to"] == me["id"] and r["case_status"] == "investigating" and r["acknowledged_at"]

        r = c.post(f"/api/events/{eid}/escalate", json={"note": "two people involved", "notify": False}, headers=h).json()
        assert r["severity"] == "high"
        assert c.post(f"/api/events/{eid}/escalate", json={"severity": "critical", "notify": False}, headers=h).json()["severity"] == "critical"
        assert c.post(f"/api/events/{eid}/escalate", json={"notify": False}, headers=h).status_code == 400

        assert c.post(f"/api/events/{eid}/notes", json={"text": "Guard dispatched"}, headers=h).json()["kind"] == "note"
        r = c.post(f"/api/events/{eid}/status", json={"status": "resolved", "disposition": "true_alarm", "note": "handled"}, headers=h).json()
        assert r["case_status"] == "resolved" and r["disposition"] == "true_alarm" and r["resolved_at"]
        r = c.post(f"/api/events/{eid}/status", json={"status": "investigating"}, headers=h).json()
        assert r["case_status"] == "investigating" and r["disposition"] is None

        kinds = [a["kind"] for a in c.get(f"/api/events/{eid}/activity", headers=h).json()]
        assert kinds[:3] == ["ack", "assign", "escalate"] and "note" in kinds and "resolve" in kinds and kinds[-1] == "reopen"
        inc = c.get(f"/api/reports/incident/{eid}", headers=h).json()
        assert inc["case"]["assignee"] == me["username"] and len(inc["case"]["activity"]) == len(kinds)

        ids = [_alert(), _alert()]
        out = c.post("/api/events/bulk", json={"ids": ids, "action": "resolve", "disposition": "false_alarm"}, headers=h).json()
        assert all(e["case_status"] == "resolved" and e["acknowledged_at"] for e in out)
        t = c.get("/api/reports/summary", headers=h).json()["totals"]
        assert t["false_alarms"] >= 2 and t["mttr_seconds"] is not None and 0 < t["false_alarm_rate"] <= 1

        # plain ack still works and moves the case on
        eid2 = _alert()
        assert c.post(f"/api/events/{eid2}/ack", headers=h).json()["case_status"] == "acknowledged"
        assert c.post(f"/api/events/{eid2}/assign", json={"user_id": 99999}, headers=h).status_code == 400


def test_counts_and_queue_filters():
    with TestClient(app) as c:
        h = _login(c)
        me = c.get("/api/auth/me", headers=h).json()
        a, b = _alert("critical"), _alert("low")
        c.post(f"/api/events/{b}/assign", json={"user_id": me["id"]}, headers=h)
        n = c.get("/api/events/counts", headers=h).json()
        assert n["unacknowledged"] >= 1 and n["critical_unacknowledged"] >= 1 and n["mine"] >= 1
        assert n["active"] >= n["unacknowledged"] + n["investigating"] - n["active"]
        ids = [e["id"] for e in c.get("/api/events?alert=true&case_status=new", headers=h).json()]
        assert a in ids and b not in ids
        ids = [e["id"] for e in c.get(f"/api/events?alert=true&assigned_to={me['id']}", headers=h).json()]
        assert b in ids and a not in ids
        ids = [e["id"] for e in c.get("/api/events?min_severity=high", headers=h).json()]
        assert a in ids and b not in ids


def test_legacy_acknowledged_rows_read_as_acknowledged():
    from datetime import datetime, timezone
    with TestClient(app) as c:
        h = _login(c)
        with SessionLocal() as db:  # row acked before the workflow existed: case_status stayed "new"
            ev = Event(category="action", type="running", severity="medium", alert=True, data={}, case_status="new",
                       acknowledged_at=datetime.now(timezone.utc))
            db.add(ev)
            db.commit()
            eid = ev.id
        new = [e["id"] for e in c.get("/api/events?alert=true&case_status=new&limit=1000", headers=h).json()]
        acked = [e["id"] for e in c.get("/api/events?alert=true&case_status=acknowledged,investigating&limit=1000", headers=h).json()]
        assert eid not in new and eid in acked
