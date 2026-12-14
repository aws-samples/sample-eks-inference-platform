"""Classifier rules for Argo CD applications and nodes (see dashboard.states)."""
from __future__ import annotations

from dashboard.classify_common import Context, alert, fmt_duration, state
from pha.loading import epoch

ARGO_PROGRESSING_SEC = 900   # Progressing: warn after this long
ARGO_OUT_OF_SYNC_SEC = 180   # OutOfSync: auto-sync normally clears it within seconds
# Apps whose Progressing is the models' own load: never an alert by itself
# (the models' states and alerts cover it).
MODEL_APPS = frozenset({"models-inference", "scale-models"})
NODE_JOIN_SEC = 180          # a new node NotReady this long is still joining
PRESSURE = ("MemoryPressure", "DiskPressure", "PIDPressure")
MEM_WARN_PCT = 80            # memory in use on a node: warn (the next pod placed there may not fit)
MEM_CRIT_PCT = 92            # ... critical
CPU_WARN_PCT = 85            # CPU in use on a node: warn


def _argo_failures(app: dict, obj: str, ctx: Context) -> list[dict]:
    name, health, out = app["name"], app.get("health"), []
    if health in ("Degraded", "Missing"):
        since = app.get("healthSince") or ctx.first_seen(("argo-health", name, health), ctx.now)
        out.append(alert("crit", f"argo-{health.lower()}", obj, None, since, f"{name} · {health}"))
    if app.get("opPhase") in ("Failed", "Error"):
        since = app.get("opStartedAt") or ctx.first_seen(("argo-op", name), ctx.now)
        out.append(alert("crit", "argo-sync-failed", obj, None, since, f"{name} · sync {app['opPhase'].lower()}",
                         app.get("opMessage")))
    return out


def argo_rules(ctx: Context) -> tuple[list[dict], list[dict]]:
    """Progressing and OutOfSync are states, alerts only past their budget
    (Progressing of the model apps never); Degraded, Missing and a failed
    sync operation are critical. Unknown ("?") and Suspended are neither."""
    states, attention = [], []
    for app in ctx.argocd:
        name, obj = app["name"], f"argocd/{app['name']}"
        attention += _argo_failures(app, obj, ctx)
        if app.get("health") == "Progressing":
            since = (app.get("healthSince") or app.get("opStartedAt")
                     or ctx.first_seen(("argo-health", name, "Progressing"), ctx.now))
            budget = None if name in MODEL_APPS else ARGO_PROGRESSING_SEC
            states.append(state("argo-progressing", obj, None, since, budget,
                                f"{name} · progressing {fmt_duration(ctx.now - since)}"))
            if budget is not None and ctx.now - since >= budget:
                attention.append(alert("warn", "argo-progressing", obj, None, since,
                                       f"{name} · Progressing for {fmt_duration(ctx.now - since)}"))
        if app.get("sync") == "OutOfSync":
            since = ctx.first_seen(("argo-sync", name, "OutOfSync"), ctx.now)
            states.append(state("argo-outofsync", obj, None, since, ARGO_OUT_OF_SYNC_SEC,
                                f"{name} · out of sync {fmt_duration(ctx.now - since)}"))
            if ctx.now - since >= ARGO_OUT_OF_SYNC_SEC:
                attention.append(alert("warn", "argo-outofsync", obj, None, since,
                                       f"{name} · OutOfSync for {fmt_duration(ctx.now - since)}"))
    return states, attention


def _pct(used, alloc) -> int | None:
    return round(used / alloc * 100) if isinstance(used, (int, float)) and alloc else None


def usage_rules(ctx: Context) -> tuple[list[dict], list[dict]]:
    """A node close to full (metrics-server usage): memory warn at MEM_WARN_PCT,
    crit at MEM_CRIT_PCT; else CPU warn at CPU_WARN_PCT. Karpenter adds a node
    when a pod cannot be scheduled, not when a node is nearly full."""
    attention = []
    for n in ctx.nodes:
        if n.get("terminating"):
            continue
        name, short = n["name"], n["name"].split(".")[0]
        pool = "managed node group" if n.get("pool") == "__mng__" else n.get("pool") or "?"
        where = f"{n.get('instance') or 'node'} in {pool}"
        mem, cpu = _pct(n.get("memUsedMi"), n.get("memAllocMi")), _pct(n.get("cpuUsedM"), n.get("cpuAllocM"))
        if mem is not None and mem >= MEM_WARN_PCT:
            since = ctx.first_seen(("node-memory", name), ctx.now)
            attention.append(alert("crit" if mem >= MEM_CRIT_PCT else "warn", "node-memory", f"node/{name}", None,
                                   since, f"{short} is at {mem}% memory",
                                   f"{where} · the next pod placed here may not fit"))
        elif cpu is not None and cpu >= CPU_WARN_PCT:
            since = ctx.first_seen(("node-cpu", name), ctx.now)
            attention.append(alert("warn", "node-cpu", f"node/{name}", None, since, f"{short} is at {cpu}% CPU",
                                   where))
    return [], attention


def _conditions(ctx: Context) -> dict[str, dict[str, dict]]:
    """node -> condition type -> condition (with lastTransitionTime)."""
    return {(n.get("metadata") or {}).get("name", ""): {c.get("type"): c for c in (n.get("status") or {}).get(
        "conditions") or []} for n in ctx.raw_nodes}


def node_rules(ctx: Context) -> tuple[list[dict], list[dict]]:
    """A NotReady node is joining for NODE_JOIN_SEC after its creation, then
    critical; memory, disk or PID pressure is a warning. Nodes Karpenter is
    removing are left out (they go NotReady by design)."""
    states, attention = [], []
    conds = _conditions(ctx)
    for n in ctx.nodes:
        if n.get("terminating"):
            continue
        name, short = n["name"], n["name"].split(".")[0]
        obj, mine = f"node/{name}", conds.get(name, {})
        if not n.get("ready"):
            created = epoch(n.get("created")) or ctx.now
            if ctx.now - created < NODE_JOIN_SEC:
                states.append(state("node-joining", obj, None, created, NODE_JOIN_SEC,
                                    f"{short} · joining {fmt_duration(ctx.now - created)}"))
            else:
                since = epoch((mine.get("Ready") or {}).get("lastTransitionTime")) or created
                attention.append(alert("crit", "node-notready", obj, None, since, f"{short} · NotReady",
                                       (mine.get("Ready") or {}).get("message")))
        for ctype in PRESSURE:
            c = mine.get(ctype) or {}
            if c.get("status") == "True":
                since = epoch(c.get("lastTransitionTime")) or ctx.first_seen(("node-pressure", name, ctype), ctx.now)
                attention.append(alert("warn", "node-pressure", obj, None, since, f"{short} · {ctype}"))
    return states, attention
