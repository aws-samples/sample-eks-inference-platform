"""What the derive loop remembers between passes: when a condition was
first seen (for states whose start Kubernetes does not report, such as an
Argo CD app going OutOfSync), the last load of each model, and the activity
feed. Owned by the derive loop (one thread); everything else in derive is
a pure function of the view, the inputs and the time."""
from __future__ import annotations

from collections.abc import Hashable

from dashboard.activity import Activity


class FirstSeen:
    """When each key was first seen in an unbroken run of derive passes. A
    key not looked up during a pass is forgotten at `sweep()`, so a
    condition that clears and comes back starts a new clock."""

    def __init__(self):
        self._since: dict[Hashable, float] = {}
        self._touched: set[Hashable] = set()

    def __call__(self, key: Hashable, now: float) -> float:
        self._touched.add(key)
        return self._since.setdefault(key, now)

    def sweep(self) -> None:
        self._since = {k: v for k, v in self._since.items() if k in self._touched}
        self._touched = set()


class Memory:
    """Everything derive keeps across passes. A fresh Memory gives the
    result of a first pass (first_seen = now)."""

    def __init__(self):
        self.first_seen = FirstSeen()
        self.last_loads: dict[str, dict] = {}        # model -> {seconds, endedAt}
        self.activity = Activity()
