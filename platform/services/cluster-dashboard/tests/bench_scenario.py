"""Scenarios on the recorded `bench` cluster (fixtures/bench_k8s.json.in):
qwen3-8b (VLLMEndpoint, g7.2xlarge Spot) and qwen3-14b (MultiNodeEndpoint,
2 x g6.8xlarge), recorded at about 08:55 UTC on 2026-12-07 while both serve.
Every recorded object is kept, with only the fields the dashboard reads
(what dashboard.k8s's projections keep, and of NodeClaims and NodePools what
dashboard.nodes reads).

`Bench` holds a deep copy of the recorded objects; tests change them (rewind
a pod to its load, make a node NotReady, ...) and derive the sections with
`sections(now)`. The derive memory is kept across calls, as in the app.
"""
from __future__ import annotations

import copy
import functools
from datetime import datetime, timezone

from dash_testlib import FIXTURES, load_fixture
from dashboard import config, dcgm, derive, k8s, prom
from dashboard.memory import Memory

RECORDED_AT = "2026-12-07T08:55:00Z"
Q8_POD = "qwen3-8b-vllm-5c575bb5cf-kkq9w"
Q14_LEADER, Q14_WORKER = "qwen3-14b-mn-0", "qwen3-14b-mn-0-1"
RTX_NODE = "ip-10-10-32-52.us-west-2.compute.internal"
L4_LEADER = "ip-10-10-10-125.us-west-2.compute.internal"
L4_WORKER = "ip-10-10-3-239.us-west-2.compute.internal"


PRICES = {"g6.8xlarge": 2.0144, "g7.2xlarge": 2.52, "m6g.large": 0.077, "m6i.xlarge": 0.192, "c5d.large": 0.096}
SPOT = {"g7.2xlarge/us-west-2c": 0.7399, "m6i.xlarge/us-west-2c": 0.0776, "c5d.large/us-west-2c": 0.0322}


def ts(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@functools.lru_cache(maxsize=1)
def _recorded() -> dict:
    return load_fixture("bench_k8s.json.in")


def _dcgm() -> dict:
    with open(f"{FIXTURES}/dcgm_metrics.txt.in", encoding="utf-8") as f:
        return dcgm.aggregate(prom.parse_text(f.read(), dcgm.METRICS))


class Bench:
    def __init__(self):
        self.raw = copy.deepcopy(_recorded())
        self.raw.setdefault("events-inference", [])
        self.inputs = {"usage": self.raw["usage"], "dcgm": _dcgm(),
                       # us-west-2 On-Demand and Spot prices as the review checked them
                       "live_prices": {"us-west-2": PRICES}, "spot_prices": {"us-west-2": SPOT}}
        self.memory = Memory()
        self.settings = config.load({"CLUSTER_NAME": "ai-platform-bench", "AWS_REGION": "us-west-2"})

    # -- lookups ----------------------------------------------------------------
    def pod(self, name: str) -> dict:
        return next(p for p in self.raw["pods"] if p["metadata"]["name"] == name)

    def node(self, name: str) -> dict:
        return next(n for n in self.raw["nodes"] if n["metadata"]["name"] == name)

    def app(self, name: str) -> dict:
        return next(a for a in self.raw["argocd"] if a["metadata"]["name"] == name)

    def endpoint(self, kind: str, name: str) -> dict:
        return next(e for e in self.raw[kind] if e["metadata"]["name"] == name)

    # -- changes ----------------------------------------------------------------
    def rewind_to_load(self, name: str, started: str, scheduled: str | None = None) -> dict:
        """The pod as it was while loading: container running since `started`, not ready."""
        pod = self.pod(name)
        cs = pod["status"]["containerStatuses"][0]
        cs.update(ready=False, started=False, state={"running": {"startedAt": started}}, restartCount=0, lastState={})
        for c in pod["status"]["conditions"]:
            if c["type"] in ("Ready", "ContainersReady"):
                c.update(status="False", lastTransitionTime=scheduled or started)
            if c["type"] == "PodScheduled" and scheduled:
                c["lastTransitionTime"] = scheduled
        self.endpoint_of(pod)["status"]["ready"] = "False"
        return pod

    def unschedule(self, name: str, created: str) -> dict:
        """The pod as it was waiting for a node."""
        pod = self.pod(name)
        pod["metadata"]["creationTimestamp"] = created
        pod["spec"]["nodeName"] = ""
        pod["status"] = {"phase": "Pending", "conditions": [
            {"type": "PodScheduled", "status": "False", "lastTransitionTime": created}]}
        self.endpoint_of(pod)["status"]["ready"] = "False"
        return pod

    def endpoint_of(self, pod: dict) -> dict:
        model = pod["metadata"]["labels"]["app.kubernetes.io/name"]
        kind = "multi-node" if pod["metadata"]["labels"]["ai-platform/serving-mode"] == "multi-node" else "vllm"
        return self.endpoint(kind, model)

    def node_condition(self, name: str, ctype: str, status: str, since: str) -> None:
        conds = self.node(name)["status"]["conditions"]
        found = next((c for c in conds if c["type"] == ctype), None)
        if found is None:
            conds.append({"type": ctype, "status": status, "lastTransitionTime": since})
        else:
            found.update(status=status, lastTransitionTime=since)

    # -- derive -------------------------------------------------------------------
    def view(self) -> dict:
        proj = {"nodes": k8s.project_node, "pods": k8s.project_pod, "argocd": k8s.project_argo,
                "nodeclaims": k8s.project_karpenter, "nodepools": k8s.project_karpenter,
                "vllm": k8s.project_cr, "multi-node": k8s.project_cr,
                "events-nodeclaim": k8s.project_event, "events-inference": k8s.project_event}
        return {name: [fn(o) for o in self.raw.get(name, [])] for name, fn in proj.items()}

    def sections(self, now: str | float = RECORDED_AT) -> dict:
        t = ts(now) if isinstance(now, str) else now
        sections, _notes = derive.compute(self.view(), self.inputs, self.settings, now=t, memory=self.memory)
        return sections
