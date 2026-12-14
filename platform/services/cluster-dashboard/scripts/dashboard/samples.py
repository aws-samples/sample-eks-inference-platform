"""Per-pod rolling sample window shared by the scraping sources.

Each pod keeps its samples of the last `window` seconds plus the newest
sample before them, so a rate always has a pair spanning the whole window.
A pod is identified by its name: a replaced pod gets a new name, a
container restart keeps it and shows as a counter reset.
"""
from __future__ import annotations

import threading


class PodSamples:
    """(time, sample) lists per pod over the last `window` s. Thread-safe."""

    def __init__(self, window: float):
        self.window = window
        self._pods: dict[str, list[tuple[float, dict]]] = {}
        self._lock = threading.Lock()

    def add(self, pod: str, at: float, sample: dict) -> None:
        with self._lock:
            samples = self._pods.setdefault(pod, [])
            samples.append((at, sample))
            # keep the window plus the newest sample before it
            while len(samples) > 2 and samples[1][0] <= at - self.window:
                samples.pop(0)

    def retain(self, pods: set[str]) -> None:
        """Drop every pod not in `pods` (gone or no longer scraped)."""
        with self._lock:
            for p in set(self._pods) - pods:
                del self._pods[p]

    def paired(self) -> dict[str, list[tuple[float, dict]]]:
        """A copy of the windows of the pods with at least two samples."""
        with self._lock:
            return {p: list(s) for p, s in self._pods.items() if len(s) >= 2}
