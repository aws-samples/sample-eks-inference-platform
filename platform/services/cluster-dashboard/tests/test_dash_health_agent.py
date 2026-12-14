"""The snapshot's `healthAgent`: on / off / stale / unknown from the agent's
heartbeat row, with the number of fixes awaiting approval."""
from datetime import datetime, timezone

import pytest

from dash_testlib import FakeConn, fixture_app
from dashboard.approvals import STALE_AFTER_SEC, health_agent

NOW = 1765090000.0


@pytest.mark.parametrize("row,pending,expected", [
    ({"state": "on", "reason": "", "updated_at": NOW - 30}, 2,
     {"state": "on", "reason": "", "pending": 2, "updatedAt": NOW - 30}),
    ({"state": "off", "reason": "no Kiro key: create the platform-health-agent-secrets Secret", "updated_at": NOW - 30}, 0,
     {"state": "off", "reason": "no Kiro key: create the platform-health-agent-secrets Secret", "pending": 0,
      "updatedAt": NOW - 30}),
    ({"state": "on", "reason": "", "updated_at": NOW - STALE_AFTER_SEC - 1}, 0,
     {"state": "stale", "reason": "no heartbeat for 5 min", "pending": 0, "updatedAt": NOW - STALE_AFTER_SEC - 1}),
    (None, 0, {"state": "unknown", "reason": "no heartbeat from the event-watcher yet", "pending": 0, "updatedAt": None}),
])
def test_health_agent_states(row, pending, expected):
    assert health_agent((True, pending, row), NOW) == expected


def test_without_the_agent_database_the_state_is_unknown():
    assert health_agent(None, NOW) == {"state": "unknown", "reason": "agent database not reachable",
                                       "pending": None, "updatedAt": None}


def test_approvals_source_reads_pending_and_the_heartbeat_on_one_connection():
    app = fixture_app()
    at = datetime.fromtimestamp(NOW, timezone.utc)
    conns = []

    def connect():
        conns.append(FakeConn([("count(*)", [(3,)]), ("FROM agent_status", [("on", "", at)])]))
        return conns[-1]
    app.approvals.connect = connect
    app._run_approvals()
    assert len(conns) == 1
    available, pending, row = app.inputs()["approvals"]
    assert (available, pending, row["state"]) == (True, 3, "on")
    app.derive_once()
    assert app.store.section("healthAgent")["pending"] == 3
    assert app.store.section("approvals") == {"available": True, "pending": 3}, "kept for compatibility"
