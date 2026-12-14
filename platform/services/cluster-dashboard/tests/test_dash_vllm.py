"""Latency of self-hosted models from vLLM's own histograms (first token and
whole request, 5-min window), scraped from each serving pod: finer buckets
than LiteLLM's (0.04/0.06/0.08 s instead of 0.05/0.1/0.25 s), where the
review found LiteLLM's p95 stuck at a bucket artifact. The in-cluster
Prometheus scrapes only llm-d pools, so the dashboard scrapes the pods."""
import os
import re

import pytest

from dash_testlib import FIXTURES
from dashboard import vllm

with open(os.path.join(FIXTURES, "vllm_metrics.txt.in"), encoding="utf-8") as f:
    RECORDED = f.read()


def bumped(text, extra):
    """`text` with `extra` observations added to every TTFT bucket >= 0.06 s
    and every e2e bucket >= 5 s (as if `extra` requests took ~50 ms / ~3 s)."""
    def add(m):
        name, le, value = m.group(1), float(m.group(2).replace("+Inf", "inf")), float(m.group(3))
        limit = 0.06 if "first_token" in name else 5.0
        return f'{m.group(0).rsplit(" ", 1)[0]} {value + extra if le >= limit else value}'
    return re.sub(r'^(vllm:\S+_bucket)\{.*?le="([^"]+)".*?\} (\S+)$', add, text, flags=re.M)


def test_parse_reads_both_histograms():
    hist = vllm.parse(RECORDED)
    assert hist["ttft"][0.08] == 881.0 and hist["ttft"][0.04] == 51.0
    assert set(hist) == {"ttft", "e2e"} and hist["e2e"][float("inf")] == 881.0


def test_quantiles_come_from_the_window_increase():
    w = vllm.Latency()
    w.add("p1", 0, vllm.parse(RECORDED))
    assert w.figures({"p1": "qwen3-8b"}) == {}, "a baseline alone is warming up"
    w.add("p1", 60, vllm.parse(bumped(RECORDED, 100)))
    f = w.figures({"p1": "qwen3-8b"})["qwen3-8b"]
    assert 40 <= f["ttftP50"] <= 60 and 40 <= f["ttftP95"] <= 60
    assert 2500 <= f["p50"] <= 5000
    assert f["requests"] == 100


def test_no_requests_in_the_window_gives_null_latency():
    w = vllm.Latency()
    w.add("p1", 0, vllm.parse(RECORDED))
    w.add("p1", 15, vllm.parse(RECORDED))
    assert w.figures({"p1": "m"})["m"] == {"ttftP50": None, "ttftP95": None, "p50": None, "p95": None,
                                           "requests": 0}


def test_replicas_of_one_model_are_summed_and_gone_pods_dropped():
    w = vllm.Latency()
    for pod in ("p1", "p2"):
        w.add(pod, 0, vllm.parse(RECORDED))
        w.add(pod, 60, vllm.parse(bumped(RECORDED, 10)))
    assert w.figures({"p1": "m", "p2": "m"})["m"]["requests"] == 20
    w.retain({"p1"})
    assert w.figures({"p1": "m"})["m"]["requests"] == 10


def pod(name, model, mode="vllm", ready=True, ip="10.0.0.9", worker=None):
    labels = {"app.kubernetes.io/name": model, "ai-platform/serving-mode": mode}
    if worker is not None:
        labels["leaderworkerset.sigs.k8s.io/worker-index"] = str(worker)
    return {"metadata": {"name": name, "namespace": "inference", "labels": labels},
            "status": {"phase": "Running", "podIP": ip,
                       "conditions": [{"type": "Ready", "status": "True" if ready else "False"}]}}


def test_targets_are_ready_serving_pods_with_an_api():
    pods = [pod("a", "a"), pod("b", "b", ready=False), pod("mn-0", "mn", "multi-node", worker=0),
            pod("mn-0-1", "mn", "multi-node", worker=1), pod("d", "d", "llm-d-disagg"), pod("l", "l", "llm-d"),
            dict(pod("x", "x"), metadata={"name": "x", "namespace": "team-a", "labels": {}})]
    assert vllm.targets(pods) == [("a", "a", "http://10.0.0.9:8000/metrics"),
                                  ("mn-0", "mn", "http://10.0.0.9:8000/metrics"),
                                  ("l", "l", "http://10.0.0.9:8000/metrics")]


@pytest.mark.parametrize("vllm_fig,lite,expected", [
    ({"ttftP50": 55, "ttftP95": 78, "p50": 2400, "p95": 4100, "requests": 9}, {"ttftP50": 75, "ttftP95": 97},
     {"ttftP50": 55, "ttftP95": 78, "p50": 2400, "p95": 4100, "latencySource": "vllm"}),
    (None, {"ttftP50": 75, "ttftP95": 97, "p50": 3487, "p95": 4849},
     {"ttftP50": 75, "ttftP95": 97, "p50": 3487, "p95": 4849, "latencySource": "litellm"}),
])
def test_model_latency_prefers_vllm_and_says_so(vllm_fig, lite, expected):
    assert vllm.model_latency("vllm", vllm_fig, lite) == expected


def test_bedrock_latency_is_litellms():
    assert vllm.model_latency("bedrock", {"ttftP50": 1}, {"ttftP50": 300})["latencySource"] == "litellm"
