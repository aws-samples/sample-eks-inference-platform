"""The agent publishes whether it is on (a heartbeat row in agent_status),
also while it idles without a Kiro key, so the dashboard can tell "agent
off" from "agent on, nothing to approve"."""
import os

import pytest

from dash_testlib import FakeConn
from pha import db as pha_db
from pha import status

DDL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "ddl.sql")


def test_ddl_creates_agent_status_idempotently():
    with open(DDL, encoding="utf-8") as f:
        ddl = f.read()
    assert "CREATE TABLE IF NOT EXISTS agent_status" in ddl
    assert "CHECK (state IN ('on', 'off'))" in ddl


def test_write_status_upserts_the_single_row():
    conn = FakeConn()
    pha_db.write_agent_status(conn, "off", status.NO_KEY_REASON)
    sql, params = conn.executed[0]
    assert sql.startswith("INSERT INTO agent_status") and "ON CONFLICT (id) DO UPDATE" in sql
    assert params == ("off", status.NO_KEY_REASON)


def test_read_status_returns_the_row_or_none():
    from datetime import datetime, timezone
    at = datetime(2026, 12, 7, 6, 0, tzinfo=timezone.utc)
    conn = FakeConn([("FROM agent_status", [("on", "", at)])])
    assert pha_db.read_agent_status(conn) == {"state": "on", "reason": "", "updated_at": at.timestamp()}
    assert pha_db.read_agent_status(FakeConn([("FROM agent_status", [])])) is None
    assert pha_db.read_agent_status(FakeConn([("FROM agent_status", RuntimeError("relation does not exist"))])) is None


class Stop:
    def __init__(self, beats):
        self.beats, self.waits = beats, []

    def is_set(self):
        return len(self.waits) >= self.beats

    def wait(self, seconds):
        self.waits.append(seconds)
        return self.is_set()


def test_heartbeat_writes_at_start_and_every_interval():
    conns = []

    def factory():
        conns.append(FakeConn())
        return conns[-1]
    status.heartbeat_loop(Stop(3), factory, "on", "", interval=60)
    writes = [s for c in conns for s, _ in c.executed if s.startswith("INSERT INTO agent_status")]
    assert len(writes) == 3 and len(conns) == 1, "one connection, a write at start and each minute"


def test_heartbeat_survives_a_database_outage():
    calls = {"n": 0}

    def factory():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("db down")
        return FakeConn()
    stop = Stop(3)
    status.heartbeat_loop(stop, factory, "off", status.NO_KEY_REASON, interval=60)
    assert calls["n"] == 2 and stop.waits == [60, 60, 60]


def test_idle_watcher_still_writes_its_heartbeat(event_watcher, monkeypatch):
    started = []
    monkeypatch.setattr(event_watcher, "PHA_ENABLED", False)
    monkeypatch.setattr(event_watcher.config, "load_incluster_config", lambda: None, raising=False)
    monkeypatch.setattr(event_watcher.signal, "signal", lambda *a: None)
    monkeypatch.setattr(event_watcher.health, "serve", lambda check: started.append("health"))
    monkeypatch.setattr(event_watcher.status, "heartbeat_loop",
                        lambda stop, factory, state, reason: started.append(("heartbeat", state, reason)))

    def sleep(_s):
        raise SystemExit(0)
    monkeypatch.setattr(event_watcher.time, "sleep", sleep)
    with pytest.raises(SystemExit):
        event_watcher.main()
    assert ("heartbeat", "off", status.NO_KEY_REASON) in started
