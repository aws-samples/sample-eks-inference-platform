"""Per-pod log ring buffers for the model-load log viewer.

The backend fetches a loading pod's log with timestamps (the first time its
last FIRST_TAIL lines, then from the newest timestamp seen) and appends the
new lines. tqdm progress bars, which vLLM redraws with \\r, collapse to their
last state; lines longer than MAX_CHARS are cut with the full text kept.
`seq` counts every line ever appended (it only grows), so the UI appends the
last (seq - its last seq) lines. A line is a plain string, or {text, full}
when it was cut. The load phase is read from vLLM's own lines.
"""
from __future__ import annotations

import re
from collections import deque

MAX_LINES = 400
MAX_CHARS = 300
FIRST_TAIL = 200
SHOWN_IN_DEPLOY = 14          # lines of the model's `deploy.log` (pre-rebuild field)

_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?Z (.*)$", re.S)
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SHARDS = re.compile(r"Loading safetensors checkpoint shards:\s+\d+% Completed \|\s*(\d+)/(\d+)")
# vLLM log markers -> phase, in load order. A phase never goes back (vLLM
# fetches its config again once the engine is up).
PHASES = ("image", "weights", "compile", "cuda-graphs", "starting")
_MARKERS = (
    ("weights", re.compile(r"Fetching \d+ files|Loading model from scratch|downloading weights|"
                           r"Loading safetensors|Loading weights|[Ss]treamer|Model loading took")),
    ("compile", re.compile(r"torch\.compile|Compiling a graph|Dynamo bytecode")),
    ("cuda-graphs", re.compile(r"Capturing CUDA graphs")),
    ("starting", re.compile(r"Graph capturing finished|Available KV cache memory|Starting vLLM (API )?server|"
                            r"Application startup complete")),
)


def _stamp_key(date: str, frac: str | None) -> tuple[str, int]:
    """Sortable (seconds, nanoseconds) of a kubelet RFC3339Nano timestamp."""
    return date, int((frac or "0").ljust(9, "0")[:9])


def clean(raw: str) -> str:
    """The last state of a line redrawn with \\r, without colour codes."""
    parts = [p for p in _ANSI.sub("", raw).split("\r") if p.strip()]
    return parts[-1].rstrip() if parts else ""


def phase_of(text: str, current: str | None) -> str | None:
    """The phase `text` shows, never one before `current`."""
    rank = PHASES.index(current) if current in PHASES else -1
    for phase, marker in _MARKERS:
        if PHASES.index(phase) > rank and marker.search(text):
            current, rank = phase, PHASES.index(phase)
    return current


class LogBuffer:
    """The last MAX_LINES lines of one pod's log. Not thread-safe: one
    source loop owns it; readers get `snapshot()` copies."""

    def __init__(self, max_lines: int = MAX_LINES):
        self._lines: deque[dict] = deque(maxlen=max_lines)
        self._seq = 0
        self._last: tuple[str, int] | None = None     # newest timestamp seen
        self._at_last: set[str] = set()                # texts seen at that timestamp
        self.phase: str | None = None
        self.progress: float | None = None

    @property
    def started(self) -> bool:
        return self._last is not None or self._seq > 0

    def since_time(self) -> str | None:
        """sinceTime (RFC3339, whole seconds) for the next fetch."""
        return f"{self._last[0]}Z" if self._last else None

    def append(self, text: str) -> int:
        """Append the lines of one fetch (with or without timestamps) that
        are newer than the last one appended; returns how many were added."""
        added = 0
        for raw in text.split("\n"):
            m = _STAMP.match(raw)
            body = m.group(3) if m else raw
            if m:
                key = _stamp_key(m.group(1), m.group(2))
                if self._last is not None and (key < self._last or (key == self._last and body in self._at_last)):
                    continue
                if key != self._last:
                    self._last, self._at_last = key, set()
                self._at_last.add(body)
            added += self._add(clean(body))
        return added

    def _add(self, line: str) -> int:
        if not line:
            return 0
        self._seq += 1
        self.phase = phase_of(line, self.phase)
        shards = _SHARDS.search(line)
        if shards and int(shards.group(2)) > 0:
            self.progress = round(int(shards.group(1)) / int(shards.group(2)), 2)
        self._lines.append({"text": line[:MAX_CHARS] + "…", "full": line} if len(line) > MAX_CHARS else line)
        return 1

    def snapshot(self) -> dict:
        """{lines, seq, phase, progress}; `progress` (weights shards n/N) only
        while the phase is weights."""
        return {"lines": [dict(ln) if isinstance(ln, dict) else ln for ln in self._lines], "seq": self._seq,
                "phase": self.phase,
                "progress": self.progress if self.phase == "weights" else None}


def tail_text(snapshot: dict | None, n: int = SHOWN_IN_DEPLOY) -> list[str]:
    """The last `n` line texts of a buffer snapshot."""
    return [line_text(ln) for ln in (snapshot or {}).get("lines", [])[-n:]]


def line_text(line) -> str:
    """The shown text of a buffered line (a string, or {text, full})."""
    return line["text"] if isinstance(line, dict) else line
