"""LiteLLM scales out with its load, and its limits hold across replicas.

Measured on 2026-12-05 (Stockholm): one LiteLLM pod (one worker, 1 CPU)
proxies ~1,100 streamed tokens/s; Qwen4-35B-A3B served 7,815 tok/s at 64
users directly and 1,104 through LiteLLM. A worker is one async Python process
(one core), so a bigger pod does not help: LiteLLM's production guide is "one
Uvicorn worker per pod and scale by adding pods", with Redis "as soon as you
run more than one proxy instance" - the rpm/tpm/parallel-request counters live
in Redis (REDIS_* environment variables), else each replica counts on its own
and a team's rpmLimit / tpmLimit apply per replica.

- A HorizontalPodAutoscaler on CPU (metrics-server is an EKS add-on of every
  cluster; KEDA comes only with the llm-d tier), at least 2 replicas.
- The Deployment sets no replicas, so Argo CD does not reset the autoscaler's.
- A pod requests the one core its worker can use.
- A Redis for the counters only: no persistence, a memory cap, reachable from
  the LiteLLM pods only (team workloads must not reach the counters).
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "platform" / "services" / "litellm"


def docs() -> list[dict]:
    out = []
    for f in sorted(DIR.glob("*.yaml")):
        out += [d for d in yaml.safe_load_all(f.read_text(encoding="utf-8")) if d]
    return out


def one(kind: str, name: str) -> dict:
    found = [d for d in docs() if d["kind"] == kind and d["metadata"]["name"] == name]
    assert len(found) == 1, (kind, name, len(found))
    return found[0]


def container(deploy: dict, name: str) -> dict:
    return next(c for c in deploy["spec"]["template"]["spec"]["containers"] if c["name"] == name)


class TestAutoscaling:
    def test_an_autoscaler_on_cpu_for_litellm(self):
        hpa = one("HorizontalPodAutoscaler", "litellm")
        assert hpa["apiVersion"] == "autoscaling/v2"
        assert hpa["spec"]["scaleTargetRef"] == {"apiVersion": "apps/v1", "kind": "Deployment", "name": "litellm"}
        assert hpa["spec"]["minReplicas"] >= 2                 # no single front door
        assert hpa["spec"]["maxReplicas"] >= 4 * hpa["spec"]["minReplicas"] // 2
        cpu = next(m for m in hpa["spec"]["metrics"] if m["type"] == "Resource")
        assert cpu["resource"]["name"] == "cpu" and 50 <= cpu["resource"]["target"]["averageUtilization"] <= 80

    def test_scale_down_waits_for_long_streams(self):
        hpa = one("HorizontalPodAutoscaler", "litellm")
        assert hpa["spec"]["behavior"]["scaleDown"]["stabilizationWindowSeconds"] >= 900

    def test_the_deployment_leaves_the_replica_count_to_the_autoscaler(self):
        assert "replicas" not in one("Deployment", "litellm")["spec"]

    def test_a_pod_requests_the_core_its_worker_uses(self):
        res = container(one("Deployment", "litellm"), "litellm")["resources"]
        assert res["requests"]["cpu"] in ("1", 1, "1000m")

    def test_a_disruption_budget_still_keeps_one_serving(self):
        pdb = one("PodDisruptionBudget", "litellm")
        assert pdb["spec"].get("maxUnavailable") == 1 or pdb["spec"].get("minAvailable") == 1


class TestSharedLimits:
    def test_litellm_counts_in_redis(self):
        env = {e["name"]: e.get("value") for e in container(one("Deployment", "litellm"), "litellm")["env"]}
        assert env["REDIS_HOST"] == "litellm-redis" and env["REDIS_PORT"] == "6379"

    def test_redis_holds_counters_only(self):
        redis = one("Deployment", "litellm-redis")
        c = container(redis, "redis")
        image = c["image"]
        assert image.startswith("redis:") and ":latest" not in image and image.count(":") == 1
        args = " ".join(c.get("args", []) + c.get("command", []))
        assert '--save ""' in args or "--save ''" in args or "--save" in c.get("args", [])
        assert "--appendonly no" in args and "--maxmemory" in args
        assert c["resources"]["limits"]["memory"]
        sc = c["securityContext"]
        assert sc["allowPrivilegeEscalation"] is False and sc["readOnlyRootFilesystem"] is True

    def test_redis_has_a_service(self):
        svc = one("Service", "litellm-redis")
        assert [p["port"] for p in svc["spec"]["ports"]] == [6379]
        assert svc["spec"]["selector"] == {"app": "litellm-redis"}

    def test_only_litellm_reaches_redis(self):
        np = one("NetworkPolicy", "litellm-redis")
        assert np["spec"]["podSelector"] == {"matchLabels": {"app": "litellm-redis"}}
        assert np["spec"]["policyTypes"] == ["Ingress"]
        (rule,) = np["spec"]["ingress"]
        assert rule["from"] == [{"podSelector": {"matchLabels": {"app": "litellm"}}}]
        assert rule["ports"] == [{"protocol": "TCP", "port": 6379}]


class TestUnderLoad:
    """Found live (2026-12-05, 128 users, 2,048 requests): a saturated worker
    answers /health/liveliness after more than the probes' 1 s, so the kubelet
    restarted busy pods and the Service dropped them (ready 4 -> 2 while 5 were
    wanted; 138 streams reset). A busy pod is not a dead one."""

    def probes(self):
        return container(one("Deployment", "litellm"), "litellm")

    def test_probes_wait_for_a_busy_worker(self):
        c = self.probes()
        for probe in ("readinessProbe", "livenessProbe"):
            assert c[probe]["timeoutSeconds"] >= 5, probe

    def test_only_a_stuck_pod_is_restarted(self):
        live = self.probes()["livenessProbe"]
        assert live["failureThreshold"] * live["periodSeconds"] >= 90

    def test_start_up_has_its_own_probe(self):
        start = self.probes()["startupProbe"]
        assert start["failureThreshold"] * start["periodSeconds"] >= 300   # database migration at start

    def test_the_autoscaler_adds_pods_before_they_saturate(self):
        hpa = one("HorizontalPodAutoscaler", "litellm")
        cpu = next(m for m in hpa["spec"]["metrics"] if m["type"] == "Resource")
        assert cpu["resource"]["target"]["averageUtilization"] <= 60

    def test_streams_finish_when_a_pod_is_removed(self):
        spec = one("Deployment", "litellm")["spec"]["template"]["spec"]
        assert spec["terminationGracePeriodSeconds"] >= 900
        assert self.probes()["lifecycle"]["preStop"]["sleep"]["seconds"] >= 5


class TestRequestsOutliveAPodThatLeaves:
    """LiteLLM cancels every request still open 30 s after SIGTERM
    (GRACEFUL_SHUTDOWN_TIMEOUT, its default) and answers it with a plain-text
    "500 Internal Server Error"; the pod's termination grace period does not
    change that. A pod is stopped by an autoscaler scale-down, a node
    replacement or a rollout, so any request older than 30 s failed with it: a
    cold start of a model scaled to zero, a long answer.

    End-to-end test, upgrade (2026-12-11): the chat that wakes a
    model at zero got that 500 after 116 s. Reproduced with
    litellm:v1.108.30-lts: SIGTERM 10 s into a 60 s request gives the 500 at
    40 s; with GRACEFUL_SHUTDOWN_TIMEOUT=840 the request ends with 200."""

    def spec(self):
        return one("Deployment", "litellm")["spec"]["template"]["spec"]

    def graceful(self) -> int:
        env = container(one("Deployment", "litellm"), "litellm")["env"]
        value = next((e["value"] for e in env if e["name"] == "GRACEFUL_SHUTDOWN_TIMEOUT"), None)
        assert value is not None, "GRACEFUL_SHUTDOWN_TIMEOUT is not set: LiteLLM cancels open requests after 30 s"
        assert isinstance(value, str)
        return int(value)

    def longest_request(self) -> int:
        import re
        import sys
        settings = yaml.safe_load(one("ConfigMap", "litellm-config")["data"]["config.yaml"])["litellm_settings"]
        sys.path.insert(0, str(ROOT / "platform/services/litellm-sync/scripts"))
        import sync_params
        rgd = (ROOT / "platform/config/kro/llmd-endpoint.yaml").read_text(encoding="utf-8")
        longest_hold = int(re.search(r'coldStartTimeoutSeconds: "integer \| default=\d+ minimum=\d+ maximum=(\d+)"', rgd).group(1))
        # A model at zero: the router's hold plus the time to answer (litellm-sync sets it per model).
        cold_start = sync_params._cold_start_params("llmdendpoints", {"minReplicas": 0,
                                                                     "coldStartTimeoutSeconds": longest_hold})["timeout"]
        return max(settings["request_timeout"], settings["stream_timeout"], cold_start)

    def test_litellm_waits_for_the_longest_request_it_allows(self):
        assert self.graceful() >= self.longest_request()

    def test_the_pod_is_given_that_long(self):
        pre_stop = container(one("Deployment", "litellm"), "litellm")["lifecycle"]["preStop"]["sleep"]["seconds"]
        # The kubelet kills the container at the grace period: the preStop
        # sleep and LiteLLM's own wait must both fit, with time to exit.
        assert pre_stop + self.graceful() + 30 <= self.spec()["terminationGracePeriodSeconds"]
