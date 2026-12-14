"""The `diagnostics` source's log fetching: one dashboard.logs.LogBuffer per
pod the deploy diagnostics show while its model loads, filled from the
pod's log API with timestamps (the last FIRST_TAIL lines first, then from
the newest timestamp seen)."""
from __future__ import annotations

from collections.abc import Callable

from dashboard.k8s import ApiError
from dashboard.logs import FIRST_TAIL, LogBuffer

LOG_TAILS_PER_RUN = 3
LOG_KEEP_SEC = 600           # s a pod's buffer is kept after it stops being shown


class LogTails:
    """`get_text(path, query)` reads a pod log. Owned by one source loop."""

    def __init__(self, get_text: Callable[[str, dict], str]):
        self.get_text = get_text
        self.buffers: dict[str, LogBuffer] = {}
        self._seen: dict[str, float] = {}        # pod -> when it was last a target
        self._turn = 0                           # where the next run starts in the targets

    def run(self, targets: list[tuple[str, str]], pods: set[str], now: float) -> tuple[dict, str | None]:
        """Fetch up to LOG_TAILS_PER_RUN of `targets` ((pod, container); the
        shown pods take turns) and return ({pod: buffer snapshot}, detail).
        A buffer is kept LOG_KEEP_SEC after its pod stops being a target and
        dropped when its pod is gone (`pods`) or its log can no longer be
        read. Raises when every fetch failed."""
        start = self._turn % len(targets) if targets else 0
        chosen = (targets[start:] + targets[:start])[:LOG_TAILS_PER_RUN]
        self._turn = start + len(chosen)
        for pod, _container in targets:
            self._seen[pod] = now
        fetched, no_log, errors = self._fetch(chosen)
        for pod in [p for p in self.buffers if p in no_log or p not in pods
                    or now - self._seen.get(p, 0) > LOG_KEEP_SEC]:
            self.buffers.pop(pod, None)
            self._seen.pop(pod, None)
        if errors and not fetched:
            raise RuntimeError("; ".join(errors)[:300])
        detail = ("some log tails failed: " + "; ".join(errors))[:300] if errors else None
        return {pod: buf.snapshot() for pod, buf in self.buffers.items()}, detail

    def _fetch(self, targets: list[tuple[str, str]]) -> tuple[set[str], set[str], list[str]]:
        """(pods fetched, pods that have no log to read, errors). One pod's
        failure never stops the others."""
        fetched, no_log, errors = set(), set(), []
        for pod, container in targets:
            buf = self.buffers.get(pod) or LogBuffer()
            query = {"container": container, "timestamps": "true"}
            query.update({"sinceTime": buf.since_time()} if buf.since_time() else {"tailLines": str(FIRST_TAIL)})
            try:
                buf.append(self.get_text(f"/api/v1/namespaces/inference/pods/{pod}/log", query))
                self.buffers[pod] = buf
                fetched.add(pod)
            except ApiError as e:
                if e.status in (400, 404):       # container still waiting to start, or the pod is gone
                    no_log.add(pod)
                else:
                    errors.append(f"{pod}: {e}")
            except Exception as e:  # connection error or timeout for this pod; reported in the source status
                errors.append(f"{pod}: {e}")
        return fetched, no_log, errors
