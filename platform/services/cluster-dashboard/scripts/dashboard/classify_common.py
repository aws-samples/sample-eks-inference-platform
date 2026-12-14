"""The classifier's input (Context) and record builders, shared by
dashboard.states (models) and dashboard.states_infra (Argo CD, nodes)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Context:
    now: float
    endpoints: list[dict] = field(default_factory=list)        # dashboard.endpoints records
    models: list[dict] = field(default_factory=list)           # dashboard.models.build_models records
    pods: list[dict] = field(default_factory=list)             # projected pods (API shape) in `inference`
    owner: dict[str, str] = field(default_factory=dict)        # pod name -> model
    budgets: dict[str, int] = field(default_factory=dict)      # model -> engine budget (s)
    nodes: list[dict] = field(default_factory=list)            # node records
    raw_nodes: list[dict] = field(default_factory=list)        # projected nodes (conditions with times)
    claims: list[dict] = field(default_factory=list)           # NodeClaim records
    provisioning: list[dict] = field(default_factory=list)     # active Karpenter warnings
    argocd: list[dict] = field(default_factory=list)           # Argo CD records
    health: dict[str, dict] = field(default_factory=dict)      # LiteLLM health check per model
    logs: dict[str, dict] = field(default_factory=dict)        # pod -> log buffer snapshot
    first_seen: Callable[[tuple, float], float] = lambda _key, now: now


def fmt_duration(seconds: float) -> str:
    """45s, 4m, 1h, 1h 5m."""
    sec = max(0, int(seconds))
    if sec < 60:
        return f"{sec}s"
    minutes = sec // 60
    if minutes < 60:
        return f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m" if minutes else f"{hours}h"


def state(kind: str, obj: str, model: str | None, since: float | None, budget: int | None, message: str,
          phase: str | None = None, progress: float | None = None) -> dict:
    return {"kind": kind, "obj": obj, "model": model, "since": since, "budget": budget, "phase": phase,
            "progress": progress, "message": message}


def alert(sev: str, kind: str, obj: str, model: str | None, since: float | None, message: str,
          detail: str | None = None) -> dict:
    return {"sev": sev, "kind": kind, "obj": obj, "model": model, "since": since, "message": message,
            "detail": detail}
