"""Serving endpoints (the kro serving kinds) as flat records, and the
model status that follows from an endpoint and its pods."""
from __future__ import annotations

from datetime import datetime

from dashboard.pods import deploy_pod
from dashboard.quantities import _int_or


# Serving kinds: kro.run/v1alpha1 in the `inference` namespace.
SERVING_KINDS = (
    ("vllmendpoints", "vllm"),
    ("llmdendpoints", "llm-d"),
    ("llmddisaggendpoints", "llm-d-disagg"),
    ("multinodeendpoints", "multi-node"),
)


# A scale-to-zero LLMDEndpoint (minReplicas 0) may take as long to start a
# replica from zero as its router holds the first request
# (coldStartTimeoutSeconds) plus this margin. The same allowance as the
# Platform Health Agent's (pha.triggers.WAKE_MARGIN_SEC; a test compares them).
WAKE_MARGIN_SEC = 120


# States in which nothing is being deployed: no deploy diagnostics, no log tail.
SETTLED = ("running", "scaled-to-zero")


def normalize_endpoint(ep: dict, mode: str) -> dict:
    """Flatten a serving CR (any of the three kinds) into one record.

    `status` is Running / Pending / Error. A kro CR in ERROR (for example a name
    collision with another endpoint's resources) can still report the colliding
    resource's replicas, so its real state and the failing condition's message
    are surfaced instead of a false "ready".

    Replica counts come from the fields each kind uses now: a VLLMEndpoint's
    spec.replicas; an LLMDEndpoint's status.replicas (the Deployment's size,
    which KEDA owns) with spec.minReplicas as the floor; an LLMDDisaggEndpoint's
    prefill/decodeMinReplicas. An LLMDEndpoint's spec.replicas and the disagg
    spec.prefillReplicas/decodeReplicas are deprecated and ignored by kro.

    An LLMDEndpoint with minReplicas 0 idles at zero replicas: kro then reports
    ready "True" (so `status` is Running) and status.scaledToZero, kept here as
    `scaledToZero`. `coldStartSec` is how long its router holds a request while
    a replica starts (None for a model that does not scale to zero)."""
    spec = ep.get("spec", {}) or {}
    status = ep.get("status", {}) or {}
    gpu_count = int(spec.get("gpuCount", 1) or 1)
    tp = int(spec.get("tensorParallelSize", 0) or 0)
    pp = int(spec.get("pipelineParallelSize", 1) or 1)
    if tp == 0:
        tp = gpu_count if pp == 1 else 1
    nodes = efa = None
    if mode == "multi-node":
        # gpuCount is per node; a group spans `nodes` of them. Tensor parallel
        # defaults to a node's GPUs, pipeline parallel to the node count.
        nodes = _int_or(spec.get("nodes"), 2)
        tp = _int_or(spec.get("tensorParallelSize"), 0) or gpu_count
        pp = _int_or(spec.get("pipelineParallelSize"), 0) or nodes
        gpu_count *= nodes
        efa = _int_or(spec.get("efaPerNode"), 0)
    prefill_n = decode_n = min_replicas = cold_start = None
    scaled_to_zero = False
    if mode == "llm-d-disagg":
        prefill_n = _int_or(spec.get("prefillMinReplicas"), 1)
        decode_n = _int_or(spec.get("decodeMinReplicas"), 1)
        replicas = prefill_n + decode_n
        avail = int(status.get("prefillReplicas", 0) or 0) + int(status.get("decodeReplicas", 0) or 0)
    elif mode == "llm-d":
        min_replicas = _int_or(spec.get("minReplicas"), 1)
        replicas = _int_or(status.get("replicas"), min_replicas)
        avail = int(status.get("availableReplicas", 0) or 0)
        scaled_to_zero = str(status.get("scaledToZero", "")).lower() == "true" and avail == 0
        if min_replicas == 0:
            cold_start = _int_or(spec.get("coldStartTimeoutSeconds"), 600)
    else:
        replicas = _int_or(spec.get("replicas"), 1)
        avail = int(status.get("availableReplicas", 0) or 0)
    ready = str(status.get("ready", "False"))
    norm = "Running" if ready == "True" else "Pending"
    kro_state = str(status.get("state", "") or "")
    recon_err = ""
    if kro_state == "ERROR":
        norm = "Error"
        for c in status.get("conditions", []) or []:
            if c.get("type") in ("Ready", "ResourcesReady") and str(c.get("status")) == "False":
                recon_err = " ".join((c.get("message", "") or "").split())[:300]
                break
    return {
        "name": ep["metadata"]["name"], "model": spec.get("model", ""), "mode": mode,
        "shared": bool(spec.get("shared", False)), "gpuCount": gpu_count, "tp": tp, "pp": pp, "nodes": nodes,
        "efaPerNode": efa,
        "replicas": replicas, "availableReplicas": avail, "minReplicas": min_replicas, "ready": ready,
        "scaledToZero": scaled_to_zero, "coldStartSec": cold_start,
        # `modelStatus` is kept for the current UI; `status` is the same value.
        "modelStatus": norm, "status": norm,
        "routerHealth": str(status.get("routerHealth", "")) if mode in ("llm-d", "llm-d-disagg") else "",
        "message": "", "kroState": kro_state, "reconcileError": recon_err,
        "prefillReplicas": prefill_n, "decodeReplicas": decode_n,
        "created": ep["metadata"].get("creationTimestamp", ""),
    }


def endpoint_records(items_by_mode: dict[str, list[dict]]) -> list[dict]:
    """Normalized endpoints of all kinds, sorted by (mode, name). A CR that
    cannot be normalized (malformed) is skipped."""
    out = []
    for _plural, mode in SERVING_KINDS:
        for ep in items_by_mode.get(mode, []):
            try:
                out.append(normalize_endpoint(ep, mode))
            except (KeyError, TypeError, ValueError):
                continue
    out.sort(key=lambda e: (e["mode"], e["name"]))
    return out


def _epoch(iso) -> float | None:
    """Kubernetes timestamp -> seconds since the epoch (None if unparseable)."""
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def waking_from_zero(ep: dict, pods: list[dict], now: float | None) -> bool:
    """True while a scale-to-zero LLMDEndpoint that is not ready starts a
    replica from zero: its newest vLLM pod (<name>-llmd-...) is younger than
    the router's hold plus WAKE_MARGIN_SEC. Karpenter adds a GPU node and vLLM
    loads the model in that time, so it is not a problem yet.

    The pod's age stands in for the Deployment's Available condition, which
    the Platform Health Agent reads (pha.triggers.waking_from_zero): the
    dashboard watches pods, not Deployments, and the pod is created in the
    moment the Deployment goes from 0 to 1."""
    hold = ep.get("coldStartSec")
    if now is None or hold is None or ep.get("ready") == "True":
        return False
    pod = deploy_pod(ep["name"], [p for p in pods if p["name"].startswith(f'{ep["name"]}-llmd-')])
    started = _epoch(pod.get("created")) if pod else None
    return started is not None and now - started < hold + WAKE_MARGIN_SEC


def model_status(ep: dict, pods: list[dict] | tuple = (), now: float | None = None) -> str:
    """error / scaled-to-zero / running / waking / deploying, from a normalized
    endpoint. "waking" needs the pods and the time (see waking_from_zero);
    without them such a model reads "deploying"."""
    if ep.get("kroState") == "ERROR":
        return "error"
    if ep.get("scaledToZero"):
        return "scaled-to-zero"
    if ep["ready"] == "True":
        return "running"
    return "waking" if waking_from_zero(ep, list(pods), now) else "deploying"


def gpu_label(ep: dict) -> str:
    """The GPUs a model holds as the UI shows them: "shared", "8×GPU", or for a
    group of nodes "2 nodes × 8 GPU (TP8 × PP2)" (gpuCount is the group's total)."""
    if ep.get("shared"):
        return "shared"
    nodes = ep.get("nodes")
    if nodes:
        per_node = ep["gpuCount"] // nodes
        return f'{nodes} nodes × {per_node} GPU (TP{ep.get("tp")} × PP{ep.get("pp")})'
    return f'{ep["gpuCount"]}×GPU'
