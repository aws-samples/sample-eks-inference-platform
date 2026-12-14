"""When a model pod is loading: one predicate for the dashboard and the agent.

A vLLM pod is not Ready for the whole load (image pull, weights, compile, CUDA
graphs). Its readiness probe fails all that time and never restarts it; vLLM
itself exits when the engine is not up within VLLM_ENGINE_READY_TIMEOUT_S
(600 s by default, 3600 s for large models). So a model pod is loading while:
it is on a node, not ready, no container restarted or failed, and less than
the budget plus a margin has passed since its container started (or, before
it started, since the pod was scheduled: image pull and init containers).

Pure functions on pods in their API shape (camelCase); `now` is seconds since
the epoch or a datetime. Imported by dashboard.states and pha.triggers.
"""
from __future__ import annotations

from datetime import datetime

MODEL_LABEL = "app.kubernetes.io/name"         # the serving CR's name, on every pod it creates
MODE_LABEL = "ai-platform/serving-mode"        # vllm | llm-d | llm-d-disagg | multi-node
ENGINE_TIMEOUT_ENV = "VLLM_ENGINE_READY_TIMEOUT_S"
DEFAULT_BUDGET_SEC = 600                       # vLLM's own default engine timeout
LOAD_MARGIN_SEC = 120                          # vLLM exits at the budget; allow its restart to show
# Container waiting reasons that mean the load failed (the kubelet retries
# forever or backs off): never "loading".
FAILED_WAITING = frozenset({
    "CrashLoopBackOff", "ImagePullBackOff", "ErrImagePull", "InvalidImageName",
    "CreateContainerConfigError", "CreateContainerError", "RunContainerError", "StartError",
})


def epoch(value) -> float | None:
    """An ISO timestamp, datetime or number -> seconds since the epoch (None if unknown)."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def engine_budget(extra_env: dict | None) -> int:
    """The model's engine timeout from its spec.extraEnv, else vLLM's default."""
    raw = (extra_env or {}).get(ENGINE_TIMEOUT_ENV)
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return DEFAULT_BUDGET_SEC
    return value if value > 0 else DEFAULT_BUDGET_SEC


def _labels(pod: dict) -> dict:
    return ((pod.get("metadata") or {}).get("labels") or {})


def is_model_pod(pod: dict) -> bool:
    """A pod a serving CR created (vLLM, llm-d or multi-node model server)."""
    return MODE_LABEL in _labels(pod) and bool(_labels(pod).get(MODEL_LABEL))


def pod_model(pod: dict) -> str | None:
    return _labels(pod).get(MODEL_LABEL) if is_model_pod(pod) else None


def _status(pod: dict) -> dict:
    return pod.get("status") or {}


def _condition(pod: dict, ctype: str) -> dict | None:
    return next((c for c in _status(pod).get("conditions") or [] if c.get("type") == ctype), None)


def _containers(pod: dict) -> list[dict]:
    return _status(pod).get("containerStatuses") or []


def pod_ready(pod: dict) -> bool:
    """The Ready condition, else every container ready."""
    cond = _condition(pod, "Ready")
    if cond is not None:
        return cond.get("status") == "True"
    cs = _containers(pod)
    return bool(cs) and all(c.get("ready") for c in cs)


def scheduled_at(pod: dict) -> float | None:
    """When the pod was bound to its node (None while it has none)."""
    if not (pod.get("spec") or {}).get("nodeName"):
        return None
    cond = _condition(pod, "PodScheduled")
    if cond and cond.get("status") == "True":
        return epoch(cond.get("lastTransitionTime"))
    return epoch(_status(pod).get("startTime"))


def started_at(pod: dict) -> float | None:
    """When the first main container started running (None before)."""
    times = [epoch(((c.get("state") or {}).get("running") or {}).get("startedAt")) for c in _containers(pod)]
    times = [t for t in times if t is not None]
    return min(times) if times else None


def load_since(pod: dict) -> float | None:
    """Start of the loading clock: container start, else scheduling."""
    return started_at(pod) or scheduled_at(pod)


def load_failure(pod: dict) -> str | None:
    """Why a pod that is not ready failed its load, or None: a failing waiting
    reason, an OOM kill, or a restart."""
    if pod_ready(pod):
        return None
    for c in (_status(pod).get("initContainerStatuses") or []) + _containers(pod):
        state, last = c.get("state") or {}, (c.get("lastState") or {}).get("terminated") or {}
        reason = (state.get("waiting") or {}).get("reason")
        if reason in FAILED_WAITING:
            return reason
        if "OOMKilled" in (last.get("reason"), (state.get("terminated") or {}).get("reason")):
            return "OOMKilled"
    restarts = max((int(c.get("restartCount") or 0) for c in _containers(pod)), default=0)
    return f"restarted ({restarts}x)" if restarts > 0 else None


def _now(now) -> float:
    value = epoch(now)
    if value is None:
        raise ValueError(f"not a time: {now!r}")
    return value


def _elapsed(pod: dict, now) -> float | None:
    """Seconds into the load of a pod that could be loading, else None."""
    phase = _status(pod).get("phase")
    if phase not in ("Running", "Pending") or pod_ready(pod) or load_failure(pod):
        return None
    since = load_since(pod)
    return None if since is None else _now(now) - since


def is_loading(pod: dict, now, budget: int = DEFAULT_BUDGET_SEC) -> bool:
    """On a node, not ready, no failure, within budget + LOAD_MARGIN_SEC."""
    elapsed = _elapsed(pod, now)
    return elapsed is not None and elapsed < budget + LOAD_MARGIN_SEC


def load_overdue(pod: dict, now, budget: int = DEFAULT_BUDGET_SEC) -> bool:
    """Still not ready, no failure, past budget + LOAD_MARGIN_SEC."""
    elapsed = _elapsed(pod, now)
    return elapsed is not None and elapsed >= budget + LOAD_MARGIN_SEC
