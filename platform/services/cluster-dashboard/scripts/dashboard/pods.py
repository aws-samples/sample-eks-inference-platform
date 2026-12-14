"""Pods as dashboard records, and which pod the diagnostics show for a model."""
from __future__ import annotations

from collections.abc import Iterable

from dashboard.k8s import LWS_GROUP_LABEL, LWS_WORKER_LABEL
from dashboard.quantities import _int_or, cpu_m, mem_mi
from pha import loading

MODEL_NAMESPACE = "inference"


def _group_fields(p: dict) -> dict:
    """For a multi-node model's pod (a LeaderWorkerSet's), its place in the
    group, `group` {index, worker} (worker 0 = the leader). Nothing for other
    pods."""
    labels = (p.get("metadata", {}) or {}).get("labels", {}) or {}
    if LWS_GROUP_LABEL not in labels:
        return {}
    return {"group": {"index": _int_or(labels.get(LWS_GROUP_LABEL), 0),
                      "worker": _int_or(labels.get(LWS_WORKER_LABEL), 0)}}


def owning_model(meta: dict, model_names: Iterable[str]) -> str | None:
    """The model a pod in `inference` belongs to: its serving label
    (app.kubernetes.io/name, set by every serving RGD) when that names a
    model; else, for an unlabelled pod, the longest model name it starts with
    followed by "-" (so `qwen` never claims `qwen-large-...`)."""
    if meta.get("namespace") != MODEL_NAMESPACE:
        return None
    names = set(model_names)
    label = (meta.get("labels") or {}).get(loading.MODEL_LABEL)
    if label and (label in names or not names):
        return label
    name = meta.get("name", "")
    return max((n for n in names if name.startswith(n + "-")), key=len, default=None)


def owned_by(model: str, pod: dict) -> bool:
    """`pod` (a record) belongs to `model`. Records built by pod_records say
    so in `model`; a record without one (hand-made, or built without the
    model names) falls back to the name."""
    if pod.get("model") is not None:
        return pod["model"] == model
    return pod.get("namespace") == MODEL_NAMESPACE and pod.get("name", "").startswith(model + "-")


def _container_fields(st: dict) -> dict:
    """startedAt (epoch s), restartCount, waiting and last terminated reason
    of the pod's main containers."""
    cs = st.get("containerStatuses", []) or []
    waiting = next(((c.get("state") or {}).get("waiting", {}).get("reason") for c in cs
                    if (c.get("state") or {}).get("waiting")), None)
    terminated = next((((c.get("lastState") or {}).get("terminated") or (c.get("state") or {}).get("terminated")
                        or {}).get("reason") for c in cs
                       if (c.get("lastState") or {}).get("terminated") or (c.get("state") or {}).get("terminated")),
                      None)
    return {"startedAt": loading.started_at({"status": st}),
            "restartCount": max((int(c.get("restartCount") or 0) for c in cs), default=0),
            "waiting": waiting or None, "terminated": terminated or None}


def pod_records(items: list[dict], model_names: Iterable[str] = ()) -> list[dict]:
    """Running and Pending pods with their summed requests, readiness,
    container state and owning model (`model_names`: the serving endpoints)."""
    names = tuple(model_names)
    out = []
    for p in items:
        st = p.get("status", {}) or {}
        phase = st.get("phase", "")
        if phase not in ("Running", "Pending"):
            continue
        reqs = [(c.get("resources", {}) or {}).get("requests", {}) or {}
                for c in (p.get("spec", {}) or {}).get("containers", []) or []]
        out.append({
            **_group_fields(p),
            "ready": loading.pod_ready(p),
            **_container_fields(st),
            "model": owning_model(p["metadata"], names),
            "name": p["metadata"]["name"],
            "namespace": p["metadata"]["namespace"],
            "node": (p.get("spec", {}) or {}).get("nodeName", ""),
            "phase": phase,
            "gpu": sum(int(r.get("nvidia.com/gpu", "0") or 0) for r in reqs),
            "cpuReqM": sum(cpu_m(r.get("cpu", "0")) for r in reqs),
            "memReqMi": sum(mem_mi(r.get("memory", "0")) for r in reqs),
            "created": p["metadata"].get("creationTimestamp", ""),
        })
    return out


def deploy_pod(name: str, pods: list[dict]) -> dict | None:
    """The pod the diagnostics show for self-hosted model `name`: its newest
    GPU pod, else its newest pod; for a multi-node model, a pod of its group
    still waiting for a node, else the group's leader. The transient LiteLLM
    register Job pod is never it."""
    cand = [p for p in pods if owned_by(name, p) and "-register" not in p["name"]]
    group = [p for p in cand if p.get("group")]
    if group:
        # A multi-node model: a pod still waiting for its node (the capacity
        # warning is its own), else the leader, whose log shows the load.
        return max(group, key=lambda p: (p.get("phase") == "Pending", p["group"]["worker"] == 0,
                                         p.get("created", "")))
    return max(cand, key=lambda p: ((p.get("gpu", 0) or 0) > 0, p.get("created", "")), default=None)
