"""Nodes, Karpenter NodePools and NodeClaims, and per-node GPU records."""
from __future__ import annotations

from dashboard.pods import owned_by
from dashboard.quantities import _int_or, cpu_m, mem_mi


def _terminating(n: dict) -> bool:
    """Karpenter is removing the node (deletionTimestamp or its disrupted taint)."""
    return bool((n.get("metadata") or {}).get("deletionTimestamp")) or any(
        t.get("key") == "karpenter.sh/disrupted" for t in ((n.get("spec", {}) or {}).get("taints") or []))


def _node_alerts(name: str, conditions: list[dict], ready: bool, terminating: bool) -> list[dict]:
    if terminating:
        return []
    alerts = [{"node": name, "issue": c["type"], "sev": "warn"} for c in conditions
              if c.get("type") in ("MemoryPressure", "DiskPressure", "PIDPressure") and c.get("status") == "True"]
    return alerts + ([] if ready else [{"node": name, "issue": "NotReady", "sev": "warn"}])


def _capacity(n: dict) -> tuple[int | None, int | None]:
    """(vCPU, memory MiB) the node has (status.capacity); None when unknown."""
    cap = (n.get("status", {}) or {}).get("capacity") or {}
    vcpu = round(cpu_m(cap["cpu"]) / 1000) if cap.get("cpu") else None
    return vcpu, (mem_mi(cap["memory"]) if cap.get("memory") else None)


def node_records(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """(every node as a dashboard record, node alerts).

    NotReady and resource-pressure conditions become alerts, except on nodes
    Karpenter is removing (deletionTimestamp or the `karpenter.sh/disrupted`
    taint): those go NotReady by design during scale-down. A NotReady node is
    still listed (`ready` false), and priced: it is billed while it joins or
    is stuck."""
    nodes, alerts = [], []
    for n in items:
        meta = n.get("metadata", {}) or {}
        labels = meta.get("labels", {}) or {}
        name = meta["name"]
        terminating = _terminating(n)
        conditions = (n.get("status", {}) or {}).get("conditions", []) or []
        ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in conditions)
        alerts += _node_alerts(name, conditions, ready, terminating)
        alloc = (n.get("status", {}) or {}).get("allocatable", {}) or {}
        zone = labels.get("topology.kubernetes.io/zone", "")
        capacity_type = labels.get("karpenter.sh/capacity-type",
                                   labels.get("eks.amazonaws.com/capacityType", "on-demand"))
        vcpu, mem_cap = _capacity(n)
        nodes.append({
            "name": name,
            "instance": labels.get("node.kubernetes.io/instance-type", "unknown"),
            "pool": labels.get("karpenter.sh/nodepool", "__mng__"),
            "zone": zone,
            "region": labels.get("topology.kubernetes.io/region", zone[:-1] if zone else ""),
            "capacity": capacity_type,
            "capacityType": "spot" if capacity_type.lower() == "spot" else "on-demand",
            "ready": ready, "terminating": terminating,
            "gpu": int(alloc.get("nvidia.com/gpu", "0")),
            "gpuProduct": labels.get("nvidia.com/gpu.product", "").replace("-", " "),
            "gpuName": gpu_name(labels),
            "gpuMemGiB": gpu_mem_gib(labels),
            "cpuAllocM": cpu_m(alloc.get("cpu", "0")),
            "memAllocMi": mem_mi(alloc.get("memory", "0")),
            "vcpu": vcpu, "memCapMi": mem_cap,
            "created": meta.get("creationTimestamp", ""),
        })
    return nodes, alerts


def gpu_name(labels: dict) -> str:
    """Short GPU name: Karpenter's instance-gpu-name ("rtx-pro-4500" -> "RTX PRO
    4500", "l4" -> "L4"), else the GPU operator's product without "NVIDIA"."""
    short = labels.get("karpenter.k8s.aws/instance-gpu-name", "")
    if short:
        return short.replace("-", " ").upper()
    return labels.get("nvidia.com/gpu.product", "").replace("-", " ").removeprefix("NVIDIA ").strip()


def gpu_mem_gib(labels: dict) -> int | None:
    """Memory of one GPU in GiB (Karpenter's label, else the GPU operator's), None if unknown."""
    for key in ("karpenter.k8s.aws/instance-gpu-memory", "nvidia.com/gpu.memory"):
        mib = _int_or(labels.get(key), None)
        if mib:
            return round(mib / 1024)
    return None


def apply_usage(nodes: list[dict], usage_items: list[dict] | None) -> None:
    """Attach metrics.k8s.io usage; None when metrics-server has no data."""
    usage = {}
    for it in usage_items or []:
        u = it.get("usage", {}) or {}
        usage[(it.get("metadata", {}) or {}).get("name", "")] = {
            "cpuUsedM": cpu_m(u.get("cpu", "0")), "memUsedMi": mem_mi(u.get("memory", "0"))}
    for n in nodes:
        n["cpuUsedM"] = usage.get(n["name"], {}).get("cpuUsedM")
        n["memUsedMi"] = usage.get(n["name"], {}).get("memUsedMi")


GPU_RESOURCE = "nvidia.com/gpu"


POOL_LABEL = "karpenter.sh/nodepool"


CAPACITY_TYPE_KEY = "karpenter.sh/capacity-type"


INSTANCE_FAMILY_KEY = "karpenter.k8s.aws/instance-family"


LAUNCH_STAGES = ("Launched", "Registered", "Initialized")


def _requirement_values(requirements: list[dict], key: str, operator: str) -> list[str]:
    return sorted({v for r in requirements if r.get("key") == key and r.get("operator") == operator
                   for v in r.get("values") or []})


def nodepool_records(items: list[dict]) -> list[dict]:
    """Karpenter NodePools as the Infrastructure view shows them, including
    pools that have no node right now: the GPU limit, how much of it is started,
    what the pool may buy, and the instance families it refuses."""
    out = []
    for pool in items:
        spec, status = pool.get("spec") or {}, pool.get("status") or {}
        template = spec.get("template") or {}
        tspec = template.get("spec") or {}
        requirements = tspec.get("requirements") or []
        used = status.get("resources") or {}
        out.append({
            "name": (pool.get("metadata") or {}).get("name", ""),
            "isGpu": any(t.get("key") == GPU_RESOURCE for t in tspec.get("taints") or []),
            "gpuLimit": _int_or((spec.get("limits") or {}).get(GPU_RESOURCE), None),
            "gpuStarted": _int_or(used.get(GPU_RESOURCE), 0),
            "nodes": _int_or(used.get("nodes"), 0),
            "capacityTypes": _requirement_values(requirements, CAPACITY_TYPE_KEY, "In"),
            "excludedFamilies": _requirement_values(requirements, INSTANCE_FAMILY_KEY, "NotIn"),
            "workload": ((template.get("metadata") or {}).get("labels") or {}).get("workload-type", ""),
        })
    return sorted(out, key=lambda p: p["name"])


def nodeclaim_records(items: list[dict]) -> list[dict]:
    """Karpenter NodeClaims with how far each got (launched, registered,
    initialized) and what it waits for. A claim that registered and never
    initializes is a node that joined without what it was started for (a GPU
    that is not reported): Karpenter does not replace it by itself."""
    out = []
    for claim in items:
        meta, status = claim.get("metadata") or {}, claim.get("status") or {}
        labels = meta.get("labels") or {}
        conditions = {c.get("type"): c for c in status.get("conditions") or []}
        done = {stage: (conditions.get(stage) or {}).get("status") == "True" for stage in LAUNCH_STAGES}
        waiting = next((stage for stage in LAUNCH_STAGES if stage in conditions and not done[stage]), "")
        blocker = conditions.get(waiting) or {}
        out.append({
            "name": meta.get("name", ""),
            "pool": labels.get(POOL_LABEL, ""),
            "instance": labels.get("node.kubernetes.io/instance-type", ""),
            "zone": labels.get("topology.kubernetes.io/zone", ""),
            "capacity": labels.get(CAPACITY_TYPE_KEY, ""),
            "created": meta.get("creationTimestamp", ""),
            "node": status.get("nodeName", ""),
            "ready": (conditions.get("Ready") or {}).get("status") == "True",
            "drifted": (conditions.get("Drifted") or {}).get("status") == "True",
            "deleting": bool(meta.get("deletionTimestamp")),
            "launched": done["Launched"], "registered": done["Registered"], "initialized": done["Initialized"],
            "waitingOn": waiting,
            "message": (blocker.get("message") or blocker.get("reason") or "")[:240],
        })
    return sorted(out, key=lambda c: c["name"])


def gpu_records(nodes: list[dict], pods: list[dict], endpoints: list[dict], util: dict) -> list[dict]:
    """Per GPU node: utilization and memory per GPU (None for a GPU its
    exporter has not reported), and the model it serves."""
    out = []
    for n in nodes:
        if n.get("gpu", 0) <= 0:
            continue
        host = n["name"].split(".")[0]
        e = util.get(host) or util.get(n["name"]) or {}
        model = next((ep["name"] for ep in endpoints for p in pods
                      if p.get("node") == n["name"] and p.get("gpu", 0) > 0
                      and owned_by(ep["name"], p)), None)
        out.append({"node": host, "instance": n["instance"],
                    "util": e.get("util") or [None] * n["gpu"],
                    "mem": e.get("mem") or [None] * n["gpu"], "model": model})
    return out


# ---------------------------------------------------------------------------
# Per-GPU data, multi-node groups, GPU summary
# ---------------------------------------------------------------------------

def _dcgm_gpus(entry: dict | None) -> list[dict] | None:
    """[{idx, util, memUsedMi, memTotalMi}] from one host's DCGM aggregate."""
    if not entry:
        return None
    if entry.get("gpus") is not None:
        return [dict(g) for g in entry["gpus"]]
    return [{"idx": i, "util": u, "memUsedMi": None, "memTotalMi": None} for i, u in enumerate(entry.get("util") or [])]


def _mem_sum(gpus: list[dict] | None, key: str) -> int | None:
    values = [g.get(key) for g in gpus or []]
    return sum(values) if values and all(v is not None for v in values) else None


def _group_roles(pods: list[dict]) -> dict[str, tuple[str, str]]:
    """node -> (model, "leader" | "worker") for the nodes of multi-node groups."""
    return {p["node"]: (p.get("model") or "", "leader" if p["group"]["worker"] == 0 else "worker")
            for p in pods if p.get("group") and p.get("node")}


def enrich_nodes(nodes: list[dict], pods: list[dict], dcgm: dict | None) -> list[dict]:
    """New node records with `gpus` (per GPU from DCGM; None while a GPU node
    is not reported, [] for a node without GPUs), `gpuMemUsedMi` /
    `gpuMemTotalMi` (sums, None when unknown), and the multi-node `group`
    (the model) and `role` a node has."""
    roles = _group_roles(pods)
    out = []
    for n in nodes:
        entry = (dcgm or {}).get(n["name"].split(".")[0]) or (dcgm or {}).get(n["name"])
        gpus = _dcgm_gpus(entry) if n.get("gpu", 0) > 0 else []
        group, role = roles.get(n["name"], (None, None))
        out.append({**n, "gpus": gpus, "gpuMemUsedMi": _mem_sum(gpus, "memUsedMi"),
                    "gpuMemTotalMi": _mem_sum(gpus, "memTotalMi"), "group": group or None, "role": role})
    return out


def gpu_summary(nodes: list[dict]) -> dict:
    """One GPU summary for every screen: `total` GPUs (DCGM's physical GPUs,
    the allocatable count for a node not reported yet), `reporting` (with a
    DCGM sample), `busy` (utilization above 0, among reporting), `avgUtil` and
    `maxUtil` over the reporting GPUs. Unknown values are None, never 0."""
    utils, total = [], 0
    for n in nodes:
        if n.get("gpu", 0) <= 0:
            continue
        gpus = n.get("gpus")
        if gpus is None:
            total += n["gpu"]
            continue
        total += len(gpus)
        utils += [g["util"] for g in gpus if g.get("util") is not None]
    if not utils:
        return {"busy": None if total else 0, "total": total, "reporting": 0, "avgUtil": None, "maxUtil": None}
    return {"busy": sum(1 for u in utils if u > 0), "total": total, "reporting": len(utils),
            "avgUtil": round(sum(utils) / len(utils)), "maxUtil": max(utils)}
