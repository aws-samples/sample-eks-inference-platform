"""Fields of a model record beyond its endpoint: where it runs
(placement), its traffic in both windows, and how long its last load took."""
from __future__ import annotations

from collections import Counter

from dashboard.k8s import LWS_WORKER_LABEL
from dashboard.pods import owned_by
from pha import loading
from pha.loading import epoch

TRAFFIC_KEYS = ("rpm", "rpmNow", "tps", "tpsNow", "inTps")


def placement(name: str, pods: list[dict], nodes_by_name: dict[str, dict]) -> dict | None:
    """Where model `name` runs: the instance type (the most common one), how
    many nodes, the GPU (name, GiB), GPUs it holds per node, Spot or
    on-demand ("mixed" when both), and the node names. None while no GPU pod
    of it has a node."""
    held: dict[str, int] = {}
    for p in pods:
        if owned_by(name, p) and p.get("node") and (p.get("gpu") or 0) > 0:
            held[p["node"]] = held.get(p["node"], 0) + p["gpu"]
    nodes = [nodes_by_name[n] for n in sorted(held) if n in nodes_by_name]
    if not nodes:
        return None
    capacity = {n.get("capacityType") for n in nodes}
    first = nodes[0]
    return {"instance": Counter(n.get("instance") for n in nodes).most_common(1)[0][0], "count": len(nodes),
            "gpu": first.get("gpuName") or first.get("gpuProduct") or None, "gpuMemGiB": first.get("gpuMemGiB"),
            "gpus": max(held.values()), "capacityType": capacity.pop() if len(capacity) == 1 else "mixed",
            "nodes": [n["name"] for n in nodes]}


def traffic(figures: dict | None, known: bool) -> dict:
    """rpm, rpmNow, tps, tpsNow, inTps and errPct of one model: its LiteLLM
    figures; 0 (errPct None) for a model without traffic; all None when the
    traffic is not known (LiteLLM metrics not read yet)."""
    if not known:
        return {**dict.fromkeys(TRAFFIC_KEYS), "errPct": None}
    if not figures:
        return {**dict.fromkeys(TRAFFIC_KEYS, 0), "errPct": None}
    return {**{k: figures.get(k) for k in TRAFFIC_KEYS}, "errPct": figures.get("errPct")}


def _ready_at(pod: dict) -> float | None:
    cond = next((c for c in (pod.get("status") or {}).get("conditions") or [] if c.get("type") == "Ready"), None)
    return epoch(cond.get("lastTransitionTime")) if cond and cond.get("status") == "True" else None


def last_loads(pods: list[dict], owner: dict[str, str], previous: dict[str, dict]) -> dict[str, dict]:
    """model -> {seconds, endedAt} of its newest load: pod creation to Ready
    of a pod that never restarted (a multi-node group's leader). Models whose
    pods are gone keep their `previous` value."""
    current: dict[str, dict] = {}
    for p in pods:
        meta = p.get("metadata") or {}
        model, ready, created = owner.get(meta.get("name", "")), _ready_at(p), epoch(meta.get("creationTimestamp"))
        worker = (meta.get("labels") or {}).get(LWS_WORKER_LABEL, "0")
        restarts = max((int(c.get("restartCount") or 0) for c in (p.get("status") or {}).get("containerStatuses")
                        or []), default=0)
        if not model or ready is None or created is None or worker != "0" or restarts or not loading.pod_ready(p):
            continue
        if ready > (current.get(model) or {}).get("endedAt", 0):
            current[model] = {"seconds": round(ready - created), "endedAt": ready}
    return {**previous, **current}
