"""Pod records: container start, restarts, readiness, waiting/terminated
reasons and the owning model, by the serving CR's label (not a name prefix,
which let model `qwen` claim the pods of `qwen-large`)."""
from dash_testlib import load_fixture
from dashboard import cost, models
from dashboard.k8s import project_pod
from pha.loading import epoch


def bench_pods():
    return [project_pod(p) for p in load_fixture("bench_k8s.json.in")["pods"]]


def raw_pod(name, labels=None, gpu="1", node="n1", phase="Running"):
    return {"metadata": {"name": name, "namespace": "inference", "creationTimestamp": "2026-12-07T06:00:00Z",
                         "labels": labels or {}},
            "spec": {"nodeName": node, "containers": [{"name": "vllm", "resources": {"requests": {"nvidia.com/gpu": gpu}}}]},
            "status": {"phase": phase, "containerStatuses": [{"name": "vllm", "ready": True, "restartCount": 0,
                                                              "state": {"running": {"startedAt": "2026-12-07T06:01:00Z"}}}]}}


def test_bench_pod_records_carry_start_restarts_readiness_and_model():
    recs = {p["name"]: p for p in models.pod_records(bench_pods(), ("qwen3-8b", "qwen3-14b"))}
    p = recs["qwen3-8b-vllm-5c575bb5cf-kkq9w"]
    assert p["startedAt"] == epoch("2026-12-07T06:25:39Z")
    assert (p["restartCount"], p["ready"], p["waiting"], p["terminated"], p["model"]) == (0, True, None, None, "qwen3-8b")
    assert recs["qwen3-14b-mn-0-1"]["model"] == "qwen3-14b"
    assert recs["autoscaling-prometheus-7fb7c77b64-mdn56"]["model"] is None
    dcgm = next(r for r in recs.values() if r["namespace"] == "gpu-operator")
    assert dcgm["model"] is None and dcgm["ready"] is True


def test_waiting_and_terminated_reasons():
    pod = raw_pod("m-vllm-1-a", {"app.kubernetes.io/name": "m"})
    pod["status"]["containerStatuses"][0].update(
        ready=False, restartCount=2, state={"waiting": {"reason": "CrashLoopBackOff", "message": "back-off"}},
        lastState={"terminated": {"reason": "OOMKilled", "exitCode": 137}})
    rec = models.pod_records([project_pod(pod)], ("m",))[0]
    assert (rec["waiting"], rec["terminated"], rec["restartCount"], rec["ready"]) == ("CrashLoopBackOff", "OOMKilled", 2, False)
    assert rec["startedAt"] is None


def test_a_longer_name_is_not_claimed_by_a_prefix():
    raw = [raw_pod("qwen-vllm-5c575bb5cf-aaaaa"), raw_pod("qwen-large-vllm-5c575bb5cf-bbbbb", node="n2")]
    recs = models.pod_records([project_pod(p) for p in raw], ("qwen", "qwen-large"))
    assert [p["model"] for p in recs] == ["qwen", "qwen-large"]
    nodes = {"n1": {"gpu": 1, "hourly": 1.0}, "n2": {"gpu": 1, "hourly": 5.0}}
    assert cost.model_cost("qwen", recs, nodes) == 1.0
    assert models.deploy_pod("qwen", recs)["name"] == "qwen-vllm-5c575bb5cf-aaaaa"


def test_the_serving_label_wins_over_the_name():
    raw = [raw_pod("qwen-large-vllm-5c575bb5cf-bbbbb", {"app.kubernetes.io/name": "qwen-large"})]
    assert models.pod_records([project_pod(p) for p in raw], ("qwen", "qwen-large"))[0]["model"] == "qwen-large"


def test_pods_outside_inference_belong_to_no_model():
    pod = raw_pod("qwen-x-1")
    pod["metadata"]["namespace"] = "team-a"
    assert models.pod_records([project_pod(pod)], ("qwen",))[0]["model"] is None
