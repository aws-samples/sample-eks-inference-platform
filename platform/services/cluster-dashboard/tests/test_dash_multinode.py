"""A MultiNodeEndpoint in the dashboard: one model on a group of nodes.

A LeaderWorkerSet runs the group: the leader pod `<name>-mn-<g>` (vLLM's API
server; it logs the model load) and workers `<name>-mn-<g>-<w>`, one per node,
each labelled with its group and worker index. Before (2026-12-05) the
dashboard counted the group's GPUs and cost right, but the UI showed a group
as unrelated nodes, had no Models tab for the kind, left the gpu-large pool
(where large models run) without a description at the end of the pools, read
"1/1 replicas" for a group of nodes, and showed the newest pod's diagnostics,
usually a worker's, whose log says nothing about the load.
"""
import copy

import pytest

from dashboard import models
from dashboard.k8s import project_pod
from test_dash_ui import NODES as NODES_PATH
from test_dash_ui import GPU_NODE, MULTINODE, NODEPOOLS, PODS, derived, drawer_of, infra_panels, items, obj, panels, row

LWS = "leaderworkerset.sigs.k8s.io/"
NODES = ["ip-10-10-11-1.eu-north-1.compute.internal", "ip-10-10-11-2.eu-north-1.compute.internal"]


def k8s_pod(name, group, worker, node, ready=True, phase="Running", created="2026-12-05T20:00:00Z"):
    return {"metadata": {"name": name, "namespace": "inference", "creationTimestamp": created,
                         "labels": {LWS + "name": "big-mn", LWS + "group-index": str(group),
                                    LWS + "worker-index": str(worker), "app.kubernetes.io/name": "big"}},
            "spec": {"nodeName": node, "containers": [
                {"name": "vllm", "resources": {"requests": {"nvidia.com/gpu": "8", "cpu": "16",
                                                            "memory": "64Gi", "vpc.amazonaws.com/efa": "32"}}}]},
            "status": {"phase": phase, "containerStatuses": [{"name": "vllm", "ready": ready, "state": {}}]}}


def group_pods(worker_ready=True, worker_phase="Running", worker_node=NODES[1]):
    raw = [k8s_pod("big-mn-0", 0, 0, NODES[0]),
           k8s_pod("big-mn-0-1", 0, 1, worker_node, ready=worker_ready, phase=worker_phase,
                   created="2026-12-05T20:00:01Z")]
    return models.pod_records([project_pod(p) for p in raw])


def endpoint(ready="True", spec=None):
    return models.normalize_endpoint(
        {"metadata": {"name": "big", "creationTimestamp": "2026-12-05T20:00:00Z"},
         "spec": {"model": "org/big", "nodes": 2, "gpuCount": 8, "efaPerNode": 32, **(spec or {})},
         "status": {"ready": ready, "availableReplicas": 1 if ready == "True" else 0}},
        "multi-node")


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

class TestPods:
    def test_the_projection_keeps_the_group_and_serving_labels(self):
        labels = project_pod(k8s_pod("big-mn-0-1", 0, 1, NODES[1]))["metadata"]["labels"]
        assert labels == {LWS + "group-index": "0", LWS + "worker-index": "1", "app.kubernetes.io/name": "big"}

    def test_a_group_pod_says_its_group_its_place_and_whether_it_is_ready(self):
        leader, worker = group_pods(worker_ready=False)
        assert leader["group"] == {"index": 0, "worker": 0} and leader["ready"] is True
        assert worker["group"] == {"index": 0, "worker": 1} and worker["ready"] is False

    def test_other_pods_are_unchanged(self):
        plain = {"metadata": {"name": "m-abc", "namespace": "inference", "creationTimestamp": "t", "labels": {}},
                 "spec": {"nodeName": "n", "containers": []}, "status": {"phase": "Running"}}
        assert "group" not in models.pod_records([project_pod(plain)])[0]


class TestModel:
    def build(self, pods, ready="True", spec=None):
        nodes = [{"name": n, "gpu": 8, "hourly": 40.0} for n in NODES]
        return models.build_models([endpoint(ready, spec)], [], models.EMPTY_LITELLM, pods, nodes)[0]

    def test_the_group_lists_its_nodes_leader_first(self):
        m = self.build(group_pods())
        assert m["group"] == {
            "nodes": 2, "tp": 8, "pp": 2, "efa": True, "efaPerNode": 32, "ready": 2, "costHr": 80.0,
            "members": [{"pod": "big-mn-0", "node": NODES[0], "index": 0, "worker": 0, "role": "leader",
                         "ready": True},
                        {"pod": "big-mn-0-1", "node": NODES[1], "index": 0, "worker": 1, "role": "worker",
                         "ready": True}]}
        assert m["costHr"] == 80.0 and m["gpu"] == "2 nodes × 8 GPU (TP8 × PP2)"

    def test_a_node_still_coming_counts_as_not_ready(self):
        m = self.build(group_pods(worker_ready=False, worker_phase="Pending", worker_node=""), ready="False")
        assert m["status"] == "deploying" and m["group"]["ready"] == 1
        assert m["group"]["members"][1]["node"] == ""

    def test_without_efa(self):
        group = self.build(group_pods(), spec={"efaPerNode": 0})["group"]
        assert (group["efaPerNode"], group["efa"]) == (0, False)

    def test_single_node_kinds_have_no_group(self):
        ep = models.normalize_endpoint({"metadata": {"name": "v"}, "spec": {"model": "x"}, "status": {}}, "vllm")
        assert models.build_models([ep], [], models.EMPTY_LITELLM, [], [])[0]["group"] is None


class TestDiagnostics:
    def test_the_leader_is_shown_while_the_group_loads(self):
        """The worker is newer by a second; its log says nothing about the load."""
        assert models.deploy_pod("big", group_pods(worker_ready=False))["name"] == "big-mn-0"

    def test_a_worker_waiting_for_its_node_is_shown(self):
        """The GPU capacity warning belongs to the pod that has no node."""
        pods = group_pods(worker_ready=False, worker_phase="Pending", worker_node="")
        assert models.deploy_pod("big", pods)["name"] == "big-mn-0-1"


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def add_group(lists):
    """The recorded cluster plus a MultiNodeEndpoint `big` on two gpu-large
    p5en nodes: the leader serves, the worker is not ready yet."""
    proto = obj(lists, NODES_PATH, GPU_NODE)
    for name in NODES:
        node = copy.deepcopy(proto)
        node["metadata"]["name"] = name
        node["metadata"]["labels"].update({"karpenter.sh/nodepool": "gpu-large", "karpenter.sh/capacity-type": "on-demand",
                                           "node.kubernetes.io/instance-type": "p5en.48xlarge",
                                           "nvidia.com/gpu.product": "NVIDIA-H200"})
        node["status"]["allocatable"].update({"nvidia.com/gpu": "8", "cpu": "191450m", "memory": "2000000Mi"})
        items(lists, NODES_PATH).append(node)
    items(lists, PODS).extend([k8s_pod("big-mn-0", 0, 0, NODES[0]),
                               k8s_pod("big-mn-0-1", 0, 1, NODES[1], ready=False, created="2026-12-05T20:00:01Z")])
    lists[MULTINODE] = {"items": [
        {"metadata": {"name": "big", "creationTimestamp": "2026-12-05T20:00:00Z"},
         "spec": {"model": "org/big", "nodes": 2, "gpuCount": 8, "efaPerNode": 32},
         "status": {"ready": "False", "availableReplicas": 0}}]}
    pool = copy.deepcopy(obj(lists, NODEPOOLS, "gpu-inference"))
    pool["metadata"]["name"] = "gpu-large"
    items(lists, NODEPOOLS).append(pool)


@pytest.fixture(scope="module")
def with_group():
    """Derived by the backend from the cluster with the group added."""
    return derived(add_group)


class TestPage:
    def test_models_has_a_multi_node_tab_and_badge(self, with_group):
        last, _ = panels(with_group)
        tabs = last["model-tabs"]
        assert 'data-tab="multi-node"' in tabs and '>Multi-node<span class="cnt">1</span>' in tabs
        big = row(last["models-body"], "big")
        assert 'class="badge2 b-mn"' in big and "1 of 2 nodes ready" in big

    def test_the_drawer_shows_the_group_its_nodes_and_its_network(self, with_group):
        _, drawers = panels(with_group)
        d = drawer_of(drawers, "big")
        assert "1 group × 2 nodes" in d and "Replicas</span>" not in d
        assert "EFA, 32 devices per node" in d
        assert d.index('data-node="' + NODES[0]) < d.index('data-node="' + NODES[1])
        # Workers are "joined" while the leader loads (review §4, loading states).
        assert "leader" in d and "worker 1" in d and "joined" in d

    def test_gpu_large_is_described_and_sorted_with_the_gpu_pools(self, with_group):
        pools = infra_panels(with_group)["infra-nodepools"]
        assert "GPU · large models (p5, p6), local NVMe" in pools
        assert pools.index(">gpu-large<") < pools.index(">managed node group<")


def test_hostile_pod_and_node_names_in_a_group_are_escaped(with_group):
    from test_dash_ui import PAYLOAD, assert_escaped, hostile, render
    bad = copy.deepcopy(with_group)
    big = next(m for m in bad["models"] if m["name"] == "big")
    big["group"]["members"] = [dict(x, pod=PAYLOAD + x["pod"], node=PAYLOAD + x["node"]) for x in big["group"]["members"]]
    big.update(name=PAYLOAD + "big", model=hostile(big["model"]))
    bad["pods"] = [dict(p, name=PAYLOAD + p["name"]) if p.get("group") else p for p in bad["pods"]]
    assert_escaped(render(bad)["written"])
