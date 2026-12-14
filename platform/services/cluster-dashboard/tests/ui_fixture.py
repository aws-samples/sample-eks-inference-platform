"""The UI-only fixture with the overhaul contract's new snapshot fields.

`fixtures/ui_overhaul_sections.json.in` holds store sections recorded at a
reference time (`_ref`). `new_sections()` moves every timestamp by the same
amount so the scene happens "now": elapsed times in pills and ages stay as
recorded. Also used to serve the page locally for visual checks
(`python3 ui_fixture.py --serve 8765`, or `... --serve 8765 snapshot.json`
for a saved `{"sections": ...}` snapshot).
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "fixtures", "ui_overhaul_sections.json.in")
EPOCH_KEYS = frozenset({"since", "ts", "updatedAt", "endedAt", "startedAt", "lastSuccess"})
ISO_KEYS = frozenset({"created", "ts", "lastScale"})


def _shift_iso(value: str, delta: float) -> str:
    try:
        t = dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return value
    return (t + dt.timedelta(seconds=delta)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _shift(obj, delta: float):
    if isinstance(obj, list):
        return [_shift(x, delta) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        if k in EPOCH_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = v + delta
        elif k in ISO_KEYS and isinstance(v, str):
            out[k] = _shift_iso(v, delta)
        else:
            out[k] = _shift(v, delta)
    return out


def new_sections(now: float | None = None) -> dict:
    """The fixture's sections, with times moved so its reference time is `now`."""
    with open(FIXTURE, encoding="utf-8") as f:
        raw = json.load(f)
    ref = raw.pop("_ref")
    raw.pop("_comment", None)
    delta = round((time.time() if now is None else now) - ref)
    return _shift(copy.deepcopy(raw), delta)


def _snapshot_file(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["sections"]


def serve(port: int, which: str) -> None:  # pragma: no cover - manual visual check
    """Serve the page with the fixture at /api/v1/snapshot (no stream: the
    page falls back to polling)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    root = os.path.dirname(HERE)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                with open(os.path.join(root, "cluster-topology.html"), "rb") as f:
                    return self._send(200, "text/html; charset=utf-8", f.read())
            if path.startswith("/fonts/"):
                p = os.path.join(root, "fonts", os.path.basename(path))
                if os.path.isfile(p):
                    with open(p, "rb") as f:
                        return self._send(200, "font/woff2", f.read())
            if path == "/api/v1/snapshot":
                sec = new_sections() if which == "new" else _snapshot_file(which)
                return self._send(200, "application/json", json.dumps({"sections": sec}).encode())
            if path == "/api/v1/investigations":
                return self._send(200, "application/json", b'{"items": []}')
            return self._send(404, "text/plain", b"not found")

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":  # pragma: no cover
    serve(int(sys.argv[2]) if len(sys.argv) > 2 else 8765, sys.argv[3] if len(sys.argv) > 3 else "new")
