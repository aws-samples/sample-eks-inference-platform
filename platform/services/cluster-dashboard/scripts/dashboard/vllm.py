"""Latency of self-hosted models from vLLM's histograms.

vLLM exports `vllm:time_to_first_token_seconds` and
`vllm:e2e_request_latency_seconds` with fine buckets. The in-cluster
Prometheus (autoscaling-prometheus) scrapes only the llm-d pools, so the
`vllm-metrics` source scrapes every serving pod's /metrics itself (port
8000, the API server; for a multi-node group only the leader serves it) and
keeps a 5-minute window of samples, like dashboard.litellm.Traffic.
Models it has no samples for keep LiteLLM's latency (`latencySource`).
"""
from __future__ import annotations

import math

from dashboard import prom
from dashboard.k8s import LWS_WORKER_LABEL
from dashboard.litellm import _increase, _ms, quantile
from dashboard.samples import PodSamples
from pha import loading

WINDOW = 300
PORT = 8000
_HISTOGRAMS = {"vllm:time_to_first_token_seconds_bucket": "ttft", "vllm:e2e_request_latency_seconds_bucket": "e2e"}
# Serving modes whose pods serve vLLM's API (and /metrics) on PORT. The
# decode pods of llm-d-disagg serve it behind a sidecar on another port:
# those models keep LiteLLM's latency.
SCRAPED_MODES = frozenset({"vllm", "llm-d", "multi-node"})


def parse(text: str) -> dict[str, dict[float, float]]:
    """{"ttft": {le: cumulative count}, "e2e": {...}}, summed over engines and label sets."""
    out: dict[str, dict[float, float]] = {"ttft": {}, "e2e": {}}
    for s in prom.parse_text(text, set(_HISTOGRAMS)):
        try:
            le = float(s.labels.get("le", "").replace("+Inf", "inf"))
        except ValueError:
            continue
        if math.isnan(s.value):
            continue
        hist = out[_HISTOGRAMS[s.name]]
        hist[le] = hist.get(le, 0.0) + s.value
    return out


def targets(pods: list[dict]) -> list[tuple[str, str, str]]:
    """(pod, model, metrics URL) of every ready model pod that serves vLLM's API."""
    out = []
    for p in pods:
        meta, st = p.get("metadata") or {}, p.get("status") or {}
        labels = meta.get("labels") or {}
        if (meta.get("namespace") != "inference" or labels.get(loading.MODE_LABEL) not in SCRAPED_MODES
                or labels.get(LWS_WORKER_LABEL, "0") != "0" or not loading.pod_model(p)):
            continue
        if st.get("phase") == "Running" and st.get("podIP") and loading.pod_ready(p):
            out.append((meta["name"], loading.pod_model(p), f"http://{st['podIP']}:{PORT}/metrics"))
    return out


class Latency(PodSamples):
    """Per-pod histogram samples over the last WINDOW s. Thread-safe."""

    def __init__(self, window: float = WINDOW):
        super().__init__(window)

    def figures(self, owner: dict[str, str]) -> dict[str, dict]:
        """{model: {ttftP50, ttftP95, p50, p95 (ms or None), requests}} for
        every model with a pod that has two samples (`owner`: pod -> model)."""
        pods = self.paired()
        acc: dict[str, dict[str, dict[float, float]]] = {}
        for pod, samples in pods.items():
            model = owner.get(pod)
            if not model:
                continue
            a = acc.setdefault(model, {"ttft": {}, "e2e": {}})
            for (_, prev), (_, cur) in zip(samples, samples[1:]):
                for h in ("ttft", "e2e"):
                    for le, v in cur[h].items():
                        a[h][le] = a[h].get(le, 0.0) + _increase(prev[h].get(le, 0.0), v)
        return {model: {"ttftP50": _ms(quantile(0.5, a["ttft"])), "ttftP95": _ms(quantile(0.95, a["ttft"])),
                        "p50": _ms(quantile(0.5, a["e2e"])), "p95": _ms(quantile(0.95, a["e2e"])),
                        "requests": round(max(a["e2e"].values(), default=0.0))}
                for model, a in acc.items()}


def model_latency(tier: str, vllm_figures: dict | None, litellm_figures: dict | None) -> dict:
    """ttftP50/ttftP95/p50/p95 of a model and their `latencySource`: vLLM's
    for a self-hosted model the vllm-metrics source has samples for, else
    LiteLLM's (always for Bedrock)."""
    keys = ("ttftP50", "ttftP95", "p50", "p95")
    if tier != "bedrock" and vllm_figures is not None:
        return {**{k: vllm_figures.get(k) for k in keys}, "latencySource": "vllm"}
    return {**{k: (litellm_figures or {}).get(k) for k in keys}, "latencySource": "litellm"}
