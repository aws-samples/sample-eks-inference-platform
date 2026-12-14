"""The agent does not investigate a model that is loading within its engine
budget (pha.loading), and measures a stuck model from its current rollout."""
from datetime import timedelta

from pha_cases import NOW, ago
from pha import triggers

RULES = triggers.Rules()


def model_pod(started_min, ready_since_min=None, restarts=0, created_min=None, labels=True):
    """A vLLM pod Running, not ready since `ready_since_min`, its container
    started `started_min` minutes ago."""
    meta = {"name": "big-vllm-5c575bb5cf-kkq9w", "namespace": "inference",
            "creationTimestamp": ago(minutes=created_min or started_min + 2),
            "ownerReferences": [{"kind": "ReplicaSet", "name": "big-vllm-5c575bb5cf"}]}
    if labels:
        meta["labels"] = {"app.kubernetes.io/name": "big", "ai-platform/serving-mode": "vllm"}
    since = ago(minutes=ready_since_min if ready_since_min is not None else started_min + 1)
    return {"metadata": meta, "spec": {"nodeName": "ip-10-0-1-1"},
            "status": {"phase": "Running", "startTime": since,
                       "conditions": [{"type": "Ready", "status": "False", "lastTransitionTime": since},
                                      {"type": "PodScheduled", "status": "True", "lastTransitionTime": since}],
                       "containerStatuses": [{"name": "vllm", "ready": False, "restartCount": restarts,
                                              "state": {"running": {"startedAt": ago(minutes=started_min)}}}]}}


def test_a_large_model_loading_within_its_budget_is_not_investigated():
    pod = model_pod(started_min=25)                       # 25 min into a 60 min budget
    assert triggers.detect_pod(pod, RULES, NOW, budget=3600) is None


def test_a_model_past_its_budget_is_investigated():
    pod = model_pod(started_min=25)
    trig = triggers.detect_pod(pod, RULES, NOW, budget=600)
    assert trig and trig[0] == "PodNotReady"


def test_the_default_budget_applies_without_a_lookup():
    assert triggers.detect_pod(model_pod(started_min=8), RULES, NOW) is None
    assert triggers.detect_pod(model_pod(started_min=15), RULES, NOW)[0] == "PodNotReady"


def test_a_restarted_model_pod_is_not_loading():
    trig = triggers.detect_pod(model_pod(started_min=11, restarts=1), RULES, NOW, budget=3600)
    assert trig and trig[0] == "PodNotReady"


def test_other_pods_keep_the_plain_threshold():
    pod = model_pod(started_min=11, labels=False)
    assert triggers.detect_pod(pod, RULES, NOW, budget=3600)[0] == "PodNotReady"


def _ep(created_min=60, extra_env=None):
    spec = {"model": "m", **({"extraEnv": extra_env} if extra_env else {})}
    return {"metadata": {"name": "big", "namespace": "inference", "creationTimestamp": ago(minutes=created_min)},
            "spec": spec, "status": {"ready": "False"}}


def test_stuck_endpoint_skips_a_loading_model():
    ep = _ep(extra_env={"VLLM_ENGINE_READY_TIMEOUT_S": "3600"})
    assert not triggers.stuck_endpoint(ep, [model_pod(started_min=30)], RULES, NOW, triggers.stuck_vllm)
    assert triggers.stuck_endpoint(_ep(), [model_pod(started_min=30)], RULES, NOW, triggers.stuck_vllm)


def test_stuck_endpoint_measures_from_the_current_rollout():
    """An old CR updated a minute ago (Recreate): its new pod is still pending."""
    pending = model_pod(started_min=1, created_min=1)
    pending["spec"]["nodeName"] = ""
    pending["status"] = {"phase": "Pending", "conditions": []}
    assert not triggers.stuck_endpoint(_ep(), [pending], RULES, NOW, triggers.stuck_vllm)
    pending["metadata"]["creationTimestamp"] = (NOW - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert triggers.stuck_endpoint(_ep(), [pending], RULES, NOW, triggers.stuck_vllm)


def test_stuck_endpoint_without_pods_uses_the_cr_age():
    assert triggers.stuck_endpoint(_ep(created_min=30), [], RULES, NOW, triggers.stuck_vllm)
    assert not triggers.stuck_endpoint(_ep(created_min=2), [], RULES, NOW, triggers.stuck_vllm)


# ---------------------------------------------------------------------------
# The watch loops look the budget and the pods up
# ---------------------------------------------------------------------------

class _Custom:
    def __init__(self, endpoints):
        self.endpoints, self.gets = endpoints, []

    def get_namespaced_custom_object(self, group, version, namespace, plural, name):
        self.gets.append((plural, name))
        if (plural, name) not in self.endpoints:
            raise LookupError(name)
        return self.endpoints[(plural, name)]

    def list_namespaced_custom_object(self, group, version, namespace, plural):
        return {"items": [ep for (pl, _n), ep in self.endpoints.items() if pl == plural]}


def test_budget_lookup_reads_the_serving_cr_once_per_ttl(pha_watch):
    watch, _ = pha_watch
    clock = [1000.0]
    custom = _Custom({("vllmendpoints", "big"): _ep(extra_env={"VLLM_ENGINE_READY_TIMEOUT_S": "3600"})})
    lookup = watch.BudgetLookup(custom, clock=lambda: clock[0])
    pod = model_pod(started_min=5)
    assert lookup(pod) == 3600 and lookup(pod) == 3600
    assert len(custom.gets) == 1
    clock[0] += watch.BUDGET_TTL
    assert lookup(pod) == 3600 and len(custom.gets) == 2
    assert lookup(model_pod(started_min=5, labels=False)) is None
    assert watch.BudgetLookup(_Custom({}))(pod) is None, "unreadable CR: the default applies"


def test_stuck_scan_skips_a_model_whose_pod_is_loading(pha_watch):
    watch, _ = pha_watch

    class Core:
        def __init__(self, pods):
            self.pods, self.selectors = pods, []

        def list_namespaced_pod(self, namespace, label_selector):
            self.selectors.append(label_selector)
            return type("L", (), {"items": self.pods})()

    custom = _Custom({("vllmendpoints", "big"): _ep(extra_env={"VLLM_ENGINE_READY_TIMEOUT_S": "3600"})})
    core = Core([model_pod(started_min=30)])
    assert watch.stuck_incidents(custom, RULES, NOW, core) == []
    assert core.selectors == ["app.kubernetes.io/name=big"]
    assert [p["name"] for p in watch.stuck_incidents(custom, RULES, NOW, Core([]))] == ["big"]
    assert [p["name"] for p in watch.stuck_incidents(custom, RULES, NOW)] == ["big"]
