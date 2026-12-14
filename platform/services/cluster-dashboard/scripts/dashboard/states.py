"""One classifier for every screen: `states` (things in progress, drawn as
pills: a model loading or waking, waiting for capacity, an Argo CD app
syncing, a node joining) and `attention` (what a human should look at: a
failure, or a state that outlived its budget).

The rules are the live review's "Alert model" table (section 4). Pure
functions over a Context built by dashboard.derive; the time is passed in,
and conditions whose start Kubernetes does not report are timed with
`first_seen` (dashboard.memory). The model-loading predicate is shared with
the Platform Health Agent (pha.loading).

state:     {kind, obj, model, since, budget, phase, progress, message}
attention: {sev, kind, obj, model, since, message, detail}
"""
from __future__ import annotations

from dashboard import states_infra
from dashboard.classify_common import Context, alert, fmt_duration, state
from dashboard.endpoints import WAKE_MARGIN_SEC
from dashboard.k8s import LWS_WORKER_LABEL
from pha import loading
from pha.loading import epoch

CAPACITY_WARN_SEC = 600      # waiting for a node: warn when nothing was launched for it by then
CAPACITY_CRIT_SEC = 1800     # ... and critical after this long in any case
HEALTH_CHECK_WARN_SEC = 300  # LiteLLM health check failing on a ready model
ROUTER_PROGRESSING_SEC = 300  # llm-d router Progressing on a model that serves or sleeps: warn after


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _pod_name(pod: dict) -> str:
    return (pod.get("metadata") or {}).get("name", "")


def _created(pod: dict) -> float | None:
    return epoch((pod.get("metadata") or {}).get("creationTimestamp"))


def _phase(pod: dict, logs: dict) -> tuple[str | None, float | None]:
    """(load phase, weights progress): from the log while the container runs;
    before, "weights" while an init container (the weights cache copy) runs,
    else "image" (pulling the image)."""
    if loading.started_at(pod) is None:
        inits = (pod.get("status") or {}).get("initContainerStatuses") or []
        running = any((c.get("state") or {}).get("running") for c in inits)
        return ("weights" if running else "image"), None
    snap = logs.get(_pod_name(pod)) or {}
    return snap.get("phase"), snap.get("progress")


def _leader_first(pods: list[dict]) -> dict:
    """The pod that shows a model's load: a multi-node group's leader, else the longest-loading one."""
    def key(p):
        worker = ((p.get("metadata") or {}).get("labels") or {}).get(LWS_WORKER_LABEL)
        return (worker not in (None, "0"), loading.load_since(p) or 0.0)
    return min(pods, key=key)


def _loading_state(name: str, pods: list[dict], budget: int, ctx: Context) -> dict:
    pod = _leader_first(pods)
    since = loading.load_since(pod)
    phase, progress = _phase(pod, ctx.logs)
    detail = phase or ""
    if phase and progress is not None:
        detail = f"{phase} {round(progress * 100)}%"
    message = f"loading {fmt_duration(ctx.now - since)} of {fmt_duration(budget)}" + (f" · {detail}" if detail else "")
    return state("model-loading", f"inference/{name}", name, since, budget, message, phase, progress)


def _capacity(name: str, pod: dict, ctx: Context) -> tuple[dict, list[dict]]:
    """Waiting for a node: a state; warn after CAPACITY_WARN_SEC when no
    NodeClaim was launched since the pod was created, crit after CAPACITY_CRIT_SEC."""
    since = _created(pod) or ctx.now
    elapsed = ctx.now - since
    launched = any(c.get("launched") and not c.get("deleting") and (epoch(c.get("created")) or 0) >= since
                   for c in ctx.claims)
    latest = max(ctx.provisioning, key=lambda e: e.get("ts") or "", default=None)
    message = f"waiting for capacity {fmt_duration(elapsed)}"
    if launched:
        message += " · node launching"
    elif latest:
        message += f" · Karpenter: {latest['reason']} (trying other types)"
    obj = f"inference/{name}"
    alerts = []
    if elapsed >= CAPACITY_CRIT_SEC:
        alerts.append(alert("crit", "model-capacity-wait", obj, name, since,
                            f"{name} · no GPU node after {fmt_duration(elapsed)}", latest and latest.get("message")))
    elif elapsed >= CAPACITY_WARN_SEC and not launched:
        alerts.append(alert("warn", "model-capacity-wait", obj, name, since,
                            f"{name} · no node launched in {fmt_duration(elapsed)}", latest and latest.get("message")))
    return state("waiting-for-capacity", obj, name, since, CAPACITY_WARN_SEC, message), alerts


def _waking(ep: dict, pods: list[dict], ctx: Context) -> dict:
    name = ep["name"]
    since = max((_created(p) or 0.0 for p in pods), default=0.0) or ctx.now
    hold = (ep.get("coldStartSec") or 0) + WAKE_MARGIN_SEC
    return state("model-waking", f"inference/{name}", name, since, hold,
                 f"waking from zero · request held · {fmt_duration(ctx.now - since)}")


def _failures(name: str, pods: list[dict]) -> list[dict]:
    out = []
    for p in pods:
        reason = loading.load_failure(p)
        if reason:
            out.append(alert("crit", "model-load-failed", f"inference/{name}", name,
                             loading.started_at(p) or _created(p), f"{name} · {reason}", _pod_name(p)))
    return out


def _router(ep: dict, ctx: Context) -> list[dict]:
    """An llm-d router that is not Healthy: it must be up to hold the request
    that wakes a model at zero and to route a serving one. Progressing warns
    after ROUTER_PROGRESSING_SEC; any other value at once."""
    name, health = ep["name"], ep.get("routerHealth") or ""
    if health in ("", "Healthy"):
        return []
    since = ctx.first_seen(("router", name, health), ctx.now)
    if health == "Progressing" and ctx.now - since < ROUTER_PROGRESSING_SEC:
        return []
    return [alert("warn", "model-router", f"inference/{name}", name, since, f"{name} · router {health}",
                  "llm-d EPP/router not Healthy")]


def classify_model(ep: dict, status: str, ctx: Context) -> tuple[list[dict], list[dict], str]:
    """(states, attention, model state) of one self-hosted model. `status`
    is its record's status (dashboard.endpoints.model_status). The router of
    a model that deploys is part of its deployment, not an alert."""
    name, obj = ep["name"], f"inference/{ep['name']}"
    if ep.get("kroState") == "ERROR":
        return [], [alert("crit", "model-error", obj, name, ctx.first_seen(("model-error", name), ctx.now),
                          f"{name} · the resource graph failed", ep.get("reconcileError") or None)], "failed"
    if ep.get("scaledToZero"):
        return [], _router(ep, ctx), "scaled-to-zero"
    pods = [p for p in ctx.pods if ctx.owner.get(_pod_name(p)) == name and "-register" not in _pod_name(p)]
    if status == "waking":
        return [_waking(ep, pods, ctx)], _router(ep, ctx), "waking"
    budget = ctx.budgets.get(name, loading.DEFAULT_BUDGET_SEC)
    states, attention = [], _failures(name, pods)
    now = ctx.now
    if busy := [p for p in pods if loading.is_loading(p, now, budget)]:
        states.append(_loading_state(name, busy, budget, ctx))
    if late := [p for p in pods if loading.load_overdue(p, now, budget)]:
        since = loading.load_since(_leader_first(late))
        attention.append(alert("warn", "model-load-slow", obj, name, since,
                               f"{name} · not ready after {fmt_duration(now - since)} "
                               f"(engine budget {fmt_duration(budget)})"))
    unscheduled = [p for p in pods if (p.get("status") or {}).get("phase") == "Pending"
                   and not (p.get("spec") or {}).get("nodeName")]
    if unscheduled:
        st, alerts = _capacity(name, min(unscheduled, key=lambda p: _created(p) or now), ctx)
        states.append(st)
        attention += alerts
    if ep.get("ready") == "True":
        attention += _router(ep, ctx)
        return states, attention, "degraded" if attention else "serving"
    if any(a["kind"] == "model-load-failed" for a in attention):
        return states, attention, "failed"
    return states, attention, "waiting-for-capacity" if unscheduled else "loading"


def health_check_rules(ctx: Context) -> list[dict]:
    """A LiteLLM health check failing on a model that serves: warn after HEALTH_CHECK_WARN_SEC."""
    out = []
    for m in ctx.models:
        if m.get("status") != "running" or (ctx.health.get(m["name"]) or {}).get("status") != "unhealthy":
            continue
        since = ctx.first_seen(("health-check", m["name"]), ctx.now)
        if ctx.now - since >= HEALTH_CHECK_WARN_SEC:
            out.append(alert("warn", "model-health-check", f"inference/{m['name']}", m["name"], since,
                             f"{m['name']} · LiteLLM health check failing for {fmt_duration(ctx.now - since)}"))
    return out


# ---------------------------------------------------------------------------
# Everything
# ---------------------------------------------------------------------------

def classify(ctx: Context) -> tuple[list[dict], list[dict], dict[str, str]]:
    """(states, attention, {model: state}) for the whole cluster. Bedrock
    models are "serving". Attention is critical first, then oldest first."""
    status = {m["name"]: m.get("status", "") for m in ctx.models}
    states, attention, model_states = [], [], {}
    for ep in ctx.endpoints:
        st, at, model_state = classify_model(ep, status.get(ep["name"], ""), ctx)
        states += st
        attention += at
        model_states[ep["name"]] = model_state
    for m in ctx.models:
        model_states.setdefault(m["name"], "serving")
    attention += health_check_rules(ctx)
    for rules in (states_infra.argo_rules, states_infra.node_rules, states_infra.usage_rules):
        st, at = rules(ctx)
        states += st
        attention += at
    states.sort(key=lambda s: (s["since"] or 0.0, s["kind"], s["obj"]))
    attention.sort(key=lambda a: (a["sev"] != "crit", a["since"] or 0.0, a["kind"], a["obj"]))
    return states, attention, model_states
