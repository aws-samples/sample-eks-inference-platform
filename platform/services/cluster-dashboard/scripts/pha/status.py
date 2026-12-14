"""The agent's heartbeat: the event watcher writes whether it is on to the
agent database (table agent_status) at start and every minute, also while it
idles without a Kiro key, so the dashboard can show "Health Agent: off"
instead of a permanent "0 approvals"."""
from __future__ import annotations

import logging
from collections.abc import Callable

from pha import db as pha_db

log = logging.getLogger("event-watcher")

HEARTBEAT_SEC = 60
NO_KEY_REASON = "no Kiro key: create the platform-health-agent-secrets Secret"


def _write(conn, conn_factory: Callable, state: str, reason: str):
    """Write one heartbeat; returns the connection to reuse (None if it broke)."""
    try:
        conn = conn or conn_factory()
        pha_db.write_agent_status(conn, state, reason)
        return conn
    except Exception as e:  # database down or table missing: retried next beat, never fatal
        log.warning("agent status heartbeat failed: %s", e)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # already unusable
                pass
        return None


def heartbeat_loop(stop, conn_factory: Callable, state: str, reason: str, interval: int = HEARTBEAT_SEC) -> None:
    """Write (state, reason) now and every `interval` s until `stop` is set.
    One connection, replaced only when a write fails."""
    conn = None
    while not stop.is_set():
        conn = _write(conn, conn_factory, state, reason)
        if stop.wait(interval):
            break
    if conn is not None:
        try:
            conn.close()
        except Exception:  # shutting down
            pass
