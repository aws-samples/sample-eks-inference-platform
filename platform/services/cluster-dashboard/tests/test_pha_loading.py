"""The shared loading predicate (pha/loading.py): when a model pod that is
not ready is still loading within its engine budget, and when it failed.

Used by the dashboard's classifier and by the agent's triggers, so both agree
on what a normal model load is."""
import copy

import pytest

from dash_testlib import load_fixture
from pha import loading

T0 = 1765088700.0          # 2026-12-07T06:25:00Z


def iso(t):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def model_pod(started=None, scheduled=T0 - 60, ready=False, restarts=0, waiting=None, last=None,
              node="ip-10-10-32-52", phase=None, init_running=False):
    """A vLLM pod in the API shape (as the bench cluster reports it)."""
    state = {"running": {"startedAt": iso(started)}} if started else {"waiting": {"reason": waiting or "PodInitializing"}}
    if started and waiting:
        state = {"waiting": {"reason": waiting}}
    conds = [{"type": "Ready", "status": "True" if ready else "False", "lastTransitionTime": iso(scheduled)}]
    if node:
        conds.append({"type": "PodScheduled", "status": "True", "lastTransitionTime": iso(scheduled)})
    return {
        "metadata": {"name": "qwen3-8b-vllm-5c575bb5cf-kkq9w", "namespace": "inference", "uid": "u1",
                     "creationTimestamp": iso(scheduled - 30),
                     "labels": {"app.kubernetes.io/name": "qwen3-8b", "ai-platform/serving-mode": "vllm"}},
        "spec": {"nodeName": node or ""},
        "status": {"phase": phase or ("Running" if started else "Pending"), "startTime": iso(scheduled),
                   "conditions": conds,
                   "initContainerStatuses": [{"name": "hf-cache-download", "ready": False, "restartCount": 0,
                                              "state": {"running": {"startedAt": iso(scheduled + 5)}}}]
                   if init_running else [],
                   "containerStatuses": [{"name": "vllm", "ready": ready, "restartCount": restarts,
                                          "state": state, "lastState": last or {}}]},
    }


def test_engine_budget_defaults_to_600_and_reads_extra_env():
    assert loading.engine_budget(None) == 600
    assert loading.engine_budget({}) == 600
    assert loading.engine_budget({"VLLM_ENGINE_READY_TIMEOUT_S": "3600"}) == 3600
    assert loading.engine_budget({"VLLM_ENGINE_READY_TIMEOUT_S": "junk"}) == 600


def test_started_container_without_restart_is_loading_within_budget_plus_margin():
    pod = model_pod(started=T0)
    assert loading.is_loading(pod, T0 + 60, 600)
    assert loading.is_loading(pod, T0 + 600 + 119, 600)
    assert not loading.is_loading(pod, T0 + 600 + 120, 600)
    assert loading.load_overdue(pod, T0 + 600 + 120, 600)
    assert loading.is_loading(pod, T0 + 3000, 3600), "a large model's budget is its own"


def test_pod_pending_on_a_node_loads_from_scheduling():
    pod = model_pod(started=None, scheduled=T0)        # image pull or init container
    assert loading.load_since(pod) == T0
    assert loading.is_loading(pod, T0 + 300, 600)
    assert not loading.is_loading(pod, T0 + 800, 600)


def test_pod_without_a_node_is_not_loading():
    pod = model_pod(started=None, node=None)
    assert loading.load_since(pod) is None
    assert not loading.is_loading(pod, T0, 600)


def test_ready_pod_is_not_loading():
    assert not loading.is_loading(model_pod(started=T0, ready=True), T0 + 10, 600)


@pytest.mark.parametrize("pod,reason", [
    (model_pod(started=T0, restarts=1), "restarted"),
    (model_pod(started=T0, waiting="CrashLoopBackOff", restarts=4), "CrashLoopBackOff"),
    (model_pod(started=None, waiting="ImagePullBackOff"), "ImagePullBackOff"),
    (model_pod(started=None, waiting="ErrImagePull"), "ErrImagePull"),
    (model_pod(started=T0, last={"terminated": {"reason": "OOMKilled", "exitCode": 137}}, restarts=1), "OOMKilled"),
])
def test_failures_during_a_load_are_not_loading(pod, reason):
    assert reason in loading.load_failure(pod)
    assert not loading.is_loading(pod, T0 + 30, 600)
    assert not loading.load_overdue(pod, T0 + 5000, 600), "a failure is reported as a failure, not as slow"


def test_a_ready_pod_that_restarted_long_ago_has_no_failure():
    assert loading.load_failure(model_pod(started=T0, ready=True, restarts=2)) is None


def test_model_pod_is_recognised_by_the_serving_label():
    assert loading.is_model_pod(model_pod(started=T0))
    other = model_pod(started=T0)
    other["metadata"]["labels"] = {"app": "litellm"}
    assert not loading.is_model_pod(other)
    assert loading.pod_model(model_pod(started=T0)) == "qwen3-8b"


def test_now_may_be_a_datetime_for_the_agent():
    from datetime import datetime, timezone
    pod = model_pod(started=T0)
    assert loading.is_loading(pod, datetime.fromtimestamp(T0 + 60, timezone.utc), 600)


def test_real_bench_pods_serving_are_not_loading():
    """The recorded qwen3-8b and qwen3-14b leader are ready: never loading."""
    pods = [p for p in load_fixture("bench_k8s.json.in")["pods"] if loading.is_model_pod(p)]
    assert {loading.pod_model(p) for p in pods} == {"qwen3-8b", "qwen3-14b"}
    now = loading.epoch("2026-12-07T08:55:00Z")
    assert not any(loading.is_loading(p, now, 600) for p in pods)
    assert all(loading.load_failure(p) is None for p in pods)


def test_real_bench_pod_rewound_to_its_load_is_loading():
    """qwen3-8b at 06:28 (weights loaded, compiling): started 06:25:39, not ready."""
    pod = copy.deepcopy(next(p for p in load_fixture("bench_k8s.json.in")["pods"]
                             if p["metadata"]["name"].startswith("qwen3-8b-vllm")))
    pod["status"]["containerStatuses"][0]["ready"] = False
    for c in pod["status"]["conditions"]:
        if c["type"] in ("Ready", "ContainersReady"):
            c["status"] = "False"
    now = loading.epoch("2026-12-07T06:28:00Z")
    assert loading.load_since(pod) == loading.epoch("2026-12-07T06:25:39Z")
    assert loading.is_loading(pod, now, 600)
