"""The activity feed, built by the backend (it was built in the browser:
local times, the time the page was opened, empty after a reload): the
Kubernetes events that matter and the state transitions the backend sees,
newest first, at most 200, the last 24 h, epoch-second times."""
import copy

from bench_scenario import L4_WORKER, Q8_POD, RECORDED_AT, Bench, ts
from dashboard.activity import KEEP_SEC, MAX_ITEMS, Activity


def event(name, reason, type_="Normal", obj=Q8_POD, kind="Pod", at="2026-12-07T08:54:00Z", message="m", ns="inference"):
    return {"metadata": {"name": name, "namespace": ns}, "type": type_, "reason": reason, "message": message,
            "count": 1, "lastTimestamp": at, "involvedObject": {"kind": kind, "name": obj, "namespace": ns},
            "source": {"component": "kubelet"}}


def test_platform_events_are_listed_newest_first_with_their_model():
    b = Bench()
    b.raw["events-inference"] = [event("e1", "Scheduled", at="2026-12-07T08:50:00Z", message="assigned to node"),
                                 event("e2", "BackOff", "Warning", at="2026-12-07T08:52:00Z", message="back-off"),
                                 event("e3", "SomethingNoisy", at="2026-12-07T08:53:00Z")]
    feed = b.sections()["activity"]
    assert [(a["kind"], a["message"]) for a in feed] == [("k8s-event", "BackOff: back-off"),
                                                         ("k8s-event", "Scheduled: assigned to node")]
    assert feed[0] == {"ts": ts("2026-12-07T08:52:00Z"), "kind": "k8s-event", "obj": f"inference/{Q8_POD}",
                       "model": "qwen3-8b", "message": "BackOff: back-off", "level": "warn"}


def test_karpenter_disruption_noise_is_left_out():
    """The recorded NodeClaim events are DisruptionBlocked (Normal, x70)."""
    assert [a for a in Bench().sections()["activity"] if a["kind"] == "k8s-event"] == []


def test_readiness_failures_of_a_loading_pod_are_left_out():
    b = Bench()
    b.rewind_to_load(Q8_POD, started="2026-12-07T08:50:00Z")
    b.raw["events-inference"] = [event("e1", "Unhealthy", "Warning", message="Readiness probe failed: refused")]
    assert [a for a in b.sections()["activity"] if a["kind"] == "k8s-event"] == []


def test_a_repeated_event_is_one_entry_with_its_latest_time():
    b = Bench()
    b.raw["events-inference"] = [event("e1", "BackOff", "Warning", at="2026-12-07T08:50:00Z")]
    b.sections()
    b.raw["events-inference"] = [event("e1", "BackOff", "Warning", at="2026-12-07T08:54:00Z")]
    feed = [a for a in b.sections()["activity"] if a["kind"] == "k8s-event"]
    assert [a["ts"] for a in feed] == [ts("2026-12-07T08:54:00Z")]


def test_model_state_transitions_are_recorded():
    b = Bench()
    saved = copy.deepcopy(b.raw)
    b.rewind_to_load(Q8_POD, started="2026-12-07T06:25:39Z")
    b.sections("2026-12-07T06:27:00Z")
    b.raw = saved
    feed = b.sections("2026-12-07T06:30:13Z")["activity"]
    (item,) = [a for a in feed if a["kind"] == "model-state"]
    assert item == {"ts": ts("2026-12-07T06:30:13Z"), "kind": "model-state", "obj": "inference/qwen3-8b",
                    "model": "qwen3-8b", "message": "qwen3-8b: loading → serving (load took 6m)", "level": "info"}


def test_the_first_pass_records_no_transition():
    assert [a for a in Bench().sections()["activity"] if a["kind"] != "k8s-event"] == []


def test_node_and_argo_transitions_are_recorded():
    b = Bench()
    b.sections()
    b.node_condition(L4_WORKER, "Ready", "False", RECORDED_AT)
    b.app("litellm")["status"]["health"] = {"status": "Degraded", "lastTransitionTime": RECORDED_AT}
    feed = b.sections(ts(RECORDED_AT) + 10)["activity"]
    msgs = {(a["kind"], a["message"]) for a in feed}
    assert ("node", "ip-10-10-3-239: ready → NotReady") in msgs
    assert ("argo", "litellm: Healthy → Degraded") in msgs


def test_a_new_node_claim_is_recorded():
    b = Bench()
    b.sections()
    claim = copy.deepcopy(b.raw["nodeclaims"][-1])
    claim["metadata"]["name"] = "gpu-inference-zz9qq"
    claim["status"]["conditions"] = [{"type": "Launched", "status": "True"}]
    b.raw["nodeclaims"].append(claim)
    feed = b.sections(ts(RECORDED_AT) + 10)["activity"]
    assert any(a["kind"] == "node" and a["obj"] == "nodeclaim/gpu-inference-zz9qq" and "launched" in a["message"]
               for a in feed)


def test_feed_keeps_24_hours_and_at_most_200_items():
    act = Activity()
    for i in range(250):
        act.add({"ts": 1000.0 + i, "kind": "node", "obj": f"node/n{i}", "model": None, "message": "x", "level": "info"})
    items = act.items(1000.0 + 250)
    assert len(items) == MAX_ITEMS and items[0]["obj"] == "node/n249"
    assert act.items(1000.0 + KEEP_SEC + 200)[-1]["ts"] >= 200 + 1000.0
    assert len(act.items(1000.0 + KEEP_SEC + 300)) == 0


def test_a_pass_before_the_lists_have_loaded_is_not_the_baseline():
    """Live on bench (2026-12-07): the first pass ran before the Kubernetes lists
    had loaded, saw nothing, and the next pass reported every node "joined" and
    every model "created → serving" at the dashboard's start time."""
    act = Activity()
    act.observe(100.0, [], [], [], [], synced=False)
    model = {"name": "qwen3-8b", "state": "serving", "lastLoad": {"seconds": 419}}
    node = {"name": "ip-10-10-32-52.us-west-2.compute.internal", "ready": True, "instance": "g7.2xlarge"}
    act.observe(115.0, [model], [node], [], [])
    assert act.items(115.0) == []
    act.observe(130.0, [dict(model, state="failed")], [node], [], [])
    assert [a["message"] for a in act.items(130.0)] == ["qwen3-8b: serving → failed"]
