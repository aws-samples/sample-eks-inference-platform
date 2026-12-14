"""The shared classifier (dashboard/states.py): `states` are things in
progress (loading, waiting for capacity, Argo syncing, a node joining) drawn
as pills; `attention` holds what a human should look at. The table in the
live review's section 4 ("Alert model") is the specification; each test
names its row. Scenarios run on the recorded bench cluster."""
import copy

import pytest

from bench_scenario import (L4_WORKER, Q8_POD, Q14_LEADER, Q14_WORKER, RECORDED_AT, RTX_NODE, iso, ts)
from bench_scenario import Bench as RecordedBench

FULL_NODE = "ip-10-10-47-215.us-west-2.compute.internal"   # c5d.large, 85% memory when recorded


class Bench(RecordedBench):
    """The recorded bench without the memory use of its one nearly full
    platform node (a warning of its own, tested below), so each scenario
    shows only the rule it is about."""

    def __init__(self):
        super().__init__()
        self.inputs["usage"] = [u for u in self.inputs["usage"] if u["metadata"]["name"] != FULL_NODE]


def kinds(items):
    return sorted((i["kind"], i.get("sev", ""), i["obj"]) for i in items)


def by_kind(items, kind):
    return [i for i in items if i["kind"] == kind]


def model(sections, name):
    return next(m for m in sections["models"] if m["name"] == name)


def test_the_recorded_cluster_serving_needs_no_attention():
    s = Bench().sections()
    assert s["attention"] == [] and s["states"] == []
    assert {m["name"]: m["state"] for m in s["models"]} == {"qwen3-8b": "serving", "qwen3-14b": "serving"}


# -- Node memory (Infrastructure's "is at N% memory", now in the shared model) ----

def test_a_nearly_full_node_is_a_warning_in_the_shared_model():
    """Row: node memory pressure, Infrastructure only before: warn. bench's
    c5d.large platform node was at 85% memory (kubectl top: 84-86%)."""
    s = RecordedBench().sections()
    (a,) = s["attention"]
    assert (a["kind"], a["sev"], a["obj"]) == ("node-memory", "warn", f"node/{FULL_NODE}")
    assert a["message"] == "ip-10-10-47-215 is at 85% memory"
    assert a["detail"] == "c5d.large in default · the next pod placed here may not fit"
    assert {m["name"]: m["state"] for m in s["models"]} == {"qwen3-8b": "serving", "qwen3-14b": "serving"}


@pytest.mark.parametrize("pct,sev", [(79, None), (80, "warn"), (91, "warn"), (92, "crit")])
def test_node_memory_thresholds(pct, sev):
    b = RecordedBench()
    node = next(n for n in b.raw["nodes"] if n["metadata"]["name"] == FULL_NODE)
    alloc_mi = int(node["status"]["allocatable"]["memory"].removesuffix("Ki")) / 1024
    for u in b.inputs["usage"]:
        if u["metadata"]["name"] == FULL_NODE:
            u["usage"] = dict(u["usage"], memory=f"{int(alloc_mi * pct / 100 * 1024) + 1024}Ki")
    found = by_kind(b.sections()["attention"], "node-memory")
    assert [a["sev"] for a in found] == ([sev] if sev else [])


# -- Model loading: container running, no restart, within the budget + margin ---------

def test_loading_within_the_budget_is_a_state_with_phase_and_progress():
    b = Bench()
    b.rewind_to_load(Q8_POD, started="2026-12-07T06:25:39Z", scheduled="2026-12-07T06:23:48Z")
    b.inputs["logs"] = {Q8_POD: {"lines": [], "seq": 9, "phase": "weights", "progress": 0.6}}
    s = b.sections("2026-12-07T06:29:39Z")
    assert s["attention"] == []
    (st,) = s["states"]
    assert (st["kind"], st["obj"], st["model"], st["phase"], st["progress"]) == (
        "model-loading", "inference/qwen3-8b", "qwen3-8b", "weights", 0.6)
    assert (st["since"], st["budget"]) == (ts("2026-12-07T06:25:39Z"), 600)
    assert st["message"] == "loading 4m of 10m · weights 60%"
    assert model(s, "qwen3-8b")["state"] == "loading"


def test_readiness_probe_failures_while_loading_are_not_alerts():
    """Row: readiness-probe failures during load: hidden while loading; muted in the drawer."""
    b = Bench()
    b.rewind_to_load(Q8_POD, started="2026-12-07T06:25:39Z")
    b.raw["events-inference"] = [{
        "metadata": {"name": "ev1", "namespace": "inference"}, "type": "Warning", "reason": "Unhealthy",
        "message": "Readiness probe failed: Get \"http://10.10.42.156:8000/health\": connect: connection refused",
        "count": 24, "lastTimestamp": "2026-12-07T06:29:30Z",
        "involvedObject": {"kind": "Pod", "name": Q8_POD, "namespace": "inference"}, "source": {"component": "kubelet"}}]
    s = b.sections("2026-12-07T06:29:39Z")
    assert s["attention"] == []
    (ev,) = model(s, "qwen3-8b")["deploy"]["events"]
    assert ev["reason"] == "Unhealthy" and ev["muted"] is True


def test_a_large_model_uses_its_own_budget():
    b = Bench()
    b.rewind_to_load(Q8_POD, started="2026-12-07T06:25:39Z")
    b.endpoint("vllm", "qwen3-8b")["spec"]["extraEnv"] = {"VLLM_ENGINE_READY_TIMEOUT_S": "3600"}
    s = b.sections("2026-12-07T06:55:39Z")                                  # 30 min in
    assert s["attention"] == [] and s["states"][0]["budget"] == 3600
    assert s["states"][0]["message"].startswith("loading 30m of 1h")


def test_past_the_budget_is_a_warning():
    b = Bench()
    b.rewind_to_load(Q8_POD, started="2026-12-07T06:25:39Z")
    s = b.sections(ts("2026-12-07T06:25:39Z") + 600 + 120)
    assert kinds(s["attention"]) == [("model-load-slow", "warn", "inference/qwen3-8b")]
    assert s["attention"][0]["since"] == ts("2026-12-07T06:25:39Z")
    assert by_kind(s["states"], "model-loading") == []


def test_image_pull_is_loading_from_scheduling():
    b = Bench()
    pod = b.rewind_to_load(Q8_POD, started="2026-12-07T06:25:39Z", scheduled="2026-12-07T06:23:48Z")
    pod["status"]["phase"] = "Pending"
    pod["status"]["containerStatuses"][0]["state"] = {"waiting": {"reason": "ContainerCreating"}}
    s = b.sections("2026-12-07T06:24:30Z")
    (st,) = s["states"]
    assert (st["kind"], st["phase"], st["since"]) == ("model-loading", "image", ts("2026-12-07T06:23:48Z"))


@pytest.mark.parametrize("change,reason", [
    ({"state": {"waiting": {"reason": "CrashLoopBackOff", "message": "back-off 5m0s"}}, "restartCount": 4},
     "CrashLoopBackOff"),
    ({"state": {"waiting": {"reason": "ImagePullBackOff", "message": "not found"}}}, "ImagePullBackOff"),
    ({"restartCount": 1, "lastState": {"terminated": {"reason": "OOMKilled", "exitCode": 137}}}, "OOMKilled"),
    ({"restartCount": 1}, "restarted (1x)"),
])
def test_failures_during_a_load_are_critical(change, reason):
    """Row: CrashLoopBackOff, ImagePullBackOff, OOMKilled, restart > 0 during load: crit."""
    b = Bench()
    pod = b.rewind_to_load(Q8_POD, started="2026-12-07T06:25:39Z")
    pod["status"]["containerStatuses"][0].update(change)
    s = b.sections("2026-12-07T06:27:00Z")
    assert kinds(s["attention"]) == [("model-load-failed", "crit", "inference/qwen3-8b")]
    assert reason in s["attention"][0]["message"]
    assert s["states"] == [] and model(s, "qwen3-8b")["state"] == "failed"


def test_a_serving_model_with_a_failing_new_pod_is_degraded():
    b = Bench()
    extra = copy.deepcopy(b.pod(Q8_POD))
    extra["metadata"]["name"] = "qwen3-8b-vllm-new-aaaaa"
    b.raw["pods"].append(extra)
    b.rewind_to_load("qwen3-8b-vllm-new-aaaaa", started="2026-12-07T08:50:00Z")
    b.endpoint("vllm", "qwen3-8b")["status"]["ready"] = "True"
    b.pod("qwen3-8b-vllm-new-aaaaa")["status"]["containerStatuses"][0]["restartCount"] = 2
    s = b.sections()
    assert model(s, "qwen3-8b")["state"] == "degraded"
    assert kinds(s["attention"]) == [("model-load-failed", "crit", "inference/qwen3-8b")]


# -- Waiting for a node, Karpenter retrying ---------------------------------------------

def test_waiting_for_capacity_is_a_state_then_warn_then_crit():
    b = Bench()
    b.unschedule(Q8_POD, created="2026-12-07T08:40:00Z")
    b.raw["events-nodeclaim"].append({
        "metadata": {"name": "ice1", "namespace": "default"}, "type": "Warning", "reason": "InsufficientCapacityError",
        "message": "NodeClaim gpu-inference-zzzzz event: Failed to launch node, insufficient capacity", "count": 1,
        "lastTimestamp": "2026-12-07T08:41:00Z", "involvedObject": {"kind": "NodeClaim", "name": "gpu-inference-zzzzz"},
        "source": {"component": "karpenter"}})
    s = b.sections("2026-12-07T08:45:00Z")
    (st,) = s["states"]
    assert (st["kind"], st["obj"], st["since"], st["budget"]) == (
        "waiting-for-capacity", "inference/qwen3-8b", ts("2026-12-07T08:40:00Z"), 600)
    assert "InsufficientCapacityError" in st["message"] and s["attention"] == []
    assert model(s, "qwen3-8b")["state"] == "waiting-for-capacity"
    s = b.sections("2026-12-07T08:51:00Z")
    assert kinds(s["attention"]) == [("model-capacity-wait", "warn", "inference/qwen3-8b")]
    s = b.sections("2026-12-07T09:11:00Z")
    assert kinds(s["attention"]) == [("model-capacity-wait", "crit", "inference/qwen3-8b")]


def test_no_warning_while_a_node_launched_for_the_pod_comes_up():
    b = Bench()
    b.unschedule(Q8_POD, created="2026-12-07T08:40:00Z")
    claim = b.raw["nodeclaims"][0]
    claim["metadata"].update(name="gpu-inference-new01", creationTimestamp="2026-12-07T08:49:00Z",
                             labels=dict(claim["metadata"]["labels"], **{"karpenter.sh/nodepool": "gpu-inference"}))
    claim["status"]["conditions"] = [{"type": "Launched", "status": "True"}, {"type": "Registered", "status": "False"}]
    s = b.sections("2026-12-07T08:51:00Z")
    assert s["attention"] == [] and "node launching" in s["states"][0]["message"]


def test_a_capacity_warning_is_cleared_once_a_later_node_of_its_pool_launched():
    """Row: ICE/provisioning event once a later NodeClaim in the pool launched: cleared."""
    b = Bench()
    b.raw["events-nodeclaim"].append({
        "metadata": {"name": "ice1", "namespace": "default"}, "type": "Warning", "reason": "InsufficientCapacityError",
        "message": "could not launch", "count": 1, "lastTimestamp": "2026-12-07T06:33:16Z",
        "involvedObject": {"kind": "NodeClaim", "name": "gpu-inference-qq7xx"}, "source": {"component": "karpenter"}})
    s = b.sections("2026-12-07T06:50:00Z")
    assert s["provisioning"] == [], "gpu-inference-2n4d6 launched at 06:37, after the event"
    b.raw["events-nodeclaim"][-1]["lastTimestamp"] = "2026-12-07T06:45:00Z"
    assert [e["reason"] for e in b.sections("2026-12-07T06:50:00Z")["provisioning"]] == ["InsufficientCapacityError"]


# -- Argo CD ----------------------------------------------------------------------------

def _progressing(b, app, since):
    b.app(app)["status"]["health"] = {"status": "Progressing", "lastTransitionTime": since}


def test_argo_progressing_is_a_state_and_warns_after_15_minutes():
    b = Bench()
    _progressing(b, "litellm", "2026-12-07T08:50:00Z")
    s = b.sections()
    assert kinds(s["states"]) == [("argo-progressing", "", "argocd/litellm")] and s["attention"] == []
    assert s["states"][0]["budget"] == 900
    _progressing(b, "litellm", "2026-12-07T08:30:00Z")
    assert kinds(b.sections()["attention"]) == [("argo-progressing", "warn", "argocd/litellm")]


def test_models_inference_progressing_never_alerts_on_its_own():
    b = Bench()
    _progressing(b, "models-inference", "2026-12-07T07:00:00Z")
    s = b.sections()
    assert s["attention"] == [] and kinds(s["states"]) == [("argo-progressing", "", "argocd/models-inference")]
    assert s["states"][0]["budget"] is None


def test_argo_progressing_without_a_transition_time_uses_the_operation_then_first_seen():
    b = Bench()
    app = b.app("litellm")
    app["status"]["health"] = {"status": "Progressing"}
    app["status"]["operationState"]["startedAt"] = "2026-12-07T08:20:00Z"
    assert b.sections()["states"][0]["since"] == ts("2026-12-07T08:20:00Z")
    app["status"]["operationState"] = {}
    first = b.sections(RECORDED_AT)["states"][0]["since"]
    assert first == ts(RECORDED_AT)
    later = b.sections(ts(RECORDED_AT) + 960)
    assert later["states"][0]["since"] == first and kinds(later["attention"]) == [
        ("argo-progressing", "warn", "argocd/litellm")]


def test_out_of_sync_warns_after_3_minutes():
    b = Bench()
    b.app("open-webui")["status"]["sync"]["status"] = "OutOfSync"
    s = b.sections()
    assert kinds(s["states"]) == [("argo-outofsync", "", "argocd/open-webui")] and s["attention"] == []
    assert kinds(b.sections(ts(RECORDED_AT) + 181)["attention"]) == [("argo-outofsync", "warn", "argocd/open-webui")]


@pytest.mark.parametrize("health,op,kind", [
    ("Degraded", None, "argo-degraded"), ("Missing", None, "argo-missing"), ("Healthy", "Failed", "argo-sync-failed"),
])
def test_argo_degraded_missing_or_failed_is_critical(health, op, kind):
    b = Bench()
    app = b.app("litellm")
    app["status"]["health"] = {"status": health, "lastTransitionTime": "2026-12-07T08:54:00Z"}
    if op:
        app["status"]["operationState"].update(phase=op, message="one or more objects failed to apply")
    assert kinds(b.sections()["attention"]) == [(kind, "crit", "argocd/litellm")]


# -- Nodes ------------------------------------------------------------------------------

def test_a_new_node_not_ready_is_joining_then_critical_and_stays_listed():
    b = Bench()
    node = b.node(L4_WORKER)
    node["metadata"]["creationTimestamp"] = "2026-12-07T08:54:00Z"
    b.node_condition(L4_WORKER, "Ready", "False", "2026-12-07T08:54:00Z")
    s = b.sections()
    assert kinds(s["states"]) == [("node-joining", "", f"node/{L4_WORKER}")] and s["attention"] == []
    assert s["states"][0]["budget"] == 180
    s = b.sections("2026-12-07T08:58:00Z")
    assert kinds(s["attention"]) == [("node-notready", "crit", f"node/{L4_WORKER}")]
    listed = next(n for n in s["nodes"] if n["name"] == L4_WORKER)
    assert listed["ready"] is False and listed["hourly"] > 0


def test_memory_pressure_is_a_warning():
    b = Bench()
    b.node_condition(RTX_NODE, "MemoryPressure", "True", "2026-12-07T08:50:00Z")
    s = b.sections()
    assert kinds(s["attention"]) == [("node-pressure", "warn", f"node/{RTX_NODE}")]
    assert s["attention"][0]["since"] == ts("2026-12-07T08:50:00Z")


# -- LiteLLM health check ---------------------------------------------------------------

def test_a_failing_health_check_on_a_ready_model_warns_after_5_minutes():
    b = Bench()
    b.inputs["litellm_api"] = {"health": {"qwen3-8b": {"status": "unhealthy"}}}
    assert b.sections()["attention"] == []
    assert kinds(b.sections(ts(RECORDED_AT) + 301)["attention"]) == [
        ("model-health-check", "warn", "inference/qwen3-8b")]
    b.inputs["litellm_api"] = {"health": {"qwen3-8b": {"status": "healthy"}}}
    assert b.sections(ts(RECORDED_AT) + 400)["attention"] == []


# -- Multi-node ------------------------------------------------------------------------

def test_multi_node_leader_loading_with_its_worker_waiting_for_a_node():
    b = Bench()
    b.rewind_to_load(Q14_LEADER, started="2026-12-07T06:35:37Z")
    b.unschedule(Q14_WORKER, created="2026-12-07T06:34:00Z")
    s = b.sections("2026-12-07T06:37:00Z")
    assert kinds(s["states"]) == [("model-loading", "", "inference/qwen3-14b"),
                                  ("waiting-for-capacity", "", "inference/qwen3-14b")]
    assert model(s, "qwen3-14b")["state"] == "waiting-for-capacity"


def test_attention_is_sorted_critical_first():
    b = Bench()
    b.node_condition(RTX_NODE, "MemoryPressure", "True", "2026-12-07T08:10:00Z")
    b.app("litellm")["status"]["health"] = {"status": "Degraded", "lastTransitionTime": "2026-12-07T08:50:00Z"}
    assert [a["sev"] for a in b.sections()["attention"]] == ["crit", "warn"]


def test_waking_from_zero_is_a_state(tmp_path):
    """The recorded dev fixture has mistral-7b waking from zero (llm-d, minReplicas 0)."""
    from dash_testlib import fixture_app
    app = fixture_app()
    app.derive_once()
    states = app.store.section("states")
    waking = [s for s in states if s["kind"] == "model-waking"]
    assert [(s["model"], s["budget"]) for s in waking] == [("mistral-7b", 600 + 120)]
    assert iso(waking[0]["since"]) == "2026-11-20T09:57:00Z"


def test_the_app_keeps_its_memory_across_derive_passes():
    """OutOfSync is timed from when the app first saw it, not from each pass."""
    from dash_testlib import FIXTURE_NOW, fixture_app
    clock = [FIXTURE_NOW]
    app = fixture_app(clock=lambda: clock[0])
    app.derive_once()
    clock[0] += 200
    app.derive_once()
    out_of_sync = [s for s in app.store.section("states") if s["kind"] == "argo-outofsync"]
    assert [s["since"] for s in out_of_sync] == [FIXTURE_NOW]
    assert any(a["kind"] == "argo-outofsync" for a in app.store.section("attention"))


# -- Scale to zero (the recorded dev fixture: phi-4-mini at zero, mistral-7b waking) --

def _models_in(attention):
    return {a.get("model") for a in attention}


def test_scaled_to_zero_and_waking_need_no_attention():
    from test_dash_ui import derived
    s = derived()
    assert {m["name"]: m["state"] for m in s["models"] if m["name"] in ("phi-4-mini", "mistral-7b")} == {
        "phi-4-mini": "scaled-to-zero", "mistral-7b": "waking"}
    # gemma-12b waits for a GPU node: a state, not (yet) an alert; the failed graph is one.
    assert _models_in(s["attention"]) == {"broken", None}
    assert [a["message"] for a in s["attention"] if a.get("model") == "broken"] == ["broken · the resource graph failed"]


def test_waking_past_the_routers_hold_is_a_wait_for_capacity():
    """The router holds a woken model's request for coldStartTimeoutSeconds
    (600) plus the backend's margin: mistral-7b, woken at 09:57, is an
    ordinary wait for capacity after 10:09; no node was launched for it."""
    from test_dash_ui import PAST_THE_HOLD, derived
    s = derived(later=PAST_THE_HOLD)
    assert model(s, "mistral-7b")["state"] == "waiting-for-capacity"
    assert [(a["kind"], a["sev"], a["message"]) for a in s["attention"] if a.get("model") == "mistral-7b"] == [
        ("model-capacity-wait", "warn", "mistral-7b · no node launched in 18m")]


def test_a_stored_health_check_of_a_model_without_a_replica_says_nothing():
    from dash_testlib import fixture_app
    from test_dash_ui import HEALTH_LATER, derived
    api = fixture_app().inputs()["litellm_api"]
    health = dict(api["health"], **{"phi-4-mini": {"status": "unhealthy"}, "mistral-7b": {"status": "unhealthy"}})
    s = derived(later=HEALTH_LATER, inputs={"litellm_api": dict(api, health=health)})
    assert not _models_in(s["attention"]) & {"phi-4-mini", "mistral-7b"}


def test_an_llmd_router_degraded_warns_at_once_and_progressing_after_5_minutes():
    """A model at zero needs its router up to hold the request that wakes it.
    Progressing warns after 5 minutes on a model that serves or sleeps;
    gemma-12b's router is part of its deployment."""
    from test_dash_ui import LLMD, derived, obj

    def router(health):
        return lambda lists: obj(lists, LLMD, "phi-4-mini")["status"].update(routerHealth=health)

    def routers(s):
        return [(a["model"], a["sev"], a["message"]) for a in s["attention"] if a["kind"] == "model-router"]
    assert routers(derived(router("Degraded"))) == [("phi-4-mini", "warn", "phi-4-mini · router Degraded")]
    assert routers(derived(router("Progressing"))) == []
    assert routers(derived(router("Progressing"), later=301)) == [
        ("phi-4-mini", "warn", "phi-4-mini · router Progressing")]
