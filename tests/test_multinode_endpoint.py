"""MultiNodeEndpoint: one model served across several GPU nodes.

vLLM's documented pattern (docs/deployment/frameworks/lws.md): a
LeaderWorkerSet group per replica, one pod per node, the same `vllm serve` on
each with --nnodes / --node-rank $(LWS_WORKER_INDEX) / --master-addr
$(LWS_LEADER_ADDRESS), the workers --headless. Tensor parallel inside a node,
pipeline parallel across nodes (vLLM's guidance for a model larger than a
node). No Ray.

- restartPolicy RecreateGroupAfterStart: a group is not recreated while one of
  its pods still waits for its node.
- One group per zone (LWS exclusive-topology annotation; v1.0.0 has no
  spec.placementPolicy): a group never spans zones.
- EFA through the device plugin: pods request vpc.amazonaws.com/efa and
  Karpenter attaches the interfaces. efaPerNode 0 requests none.
- The fields of the other tiers mean the same here (image, layout, precision,
  streamFromCache, parsers).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from test_litellm_sync_delete import sync  # noqa: F401 - module fixture (stubs kubernetes)
from test_model_coverage import IMAGE_EXPR, LAYOUT_PIECES
from test_weights_streaming import LOAD_FORMAT_PIECE, MODEL_PATH_EXPR

ROOT = Path(__file__).resolve().parents[1]
RGD_PATH = ROOT / "platform/config/kro/multinode-endpoint.yaml"
VLLM_RGD = ROOT / "platform/config/kro/vllm-endpoint.yaml"


@pytest.fixture(scope="module")
def rgd() -> dict:
    return yaml.safe_load(RGD_PATH.read_text(encoding="utf-8"))


def _res(rgd: dict, rid: str) -> dict:
    return next(r for r in rgd["spec"]["resources"] if r["id"] == rid)


def _pod(rgd: dict, role: str) -> dict:
    lwt = _res(rgd, "lws")["template"]["spec"]["leaderWorkerTemplate"]
    return lwt[f"{role}Template"]["spec"]


def _vllm(pod: dict) -> dict:
    (c,) = [c for c in pod["containers"] if c.get("command") == ["vllm", "serve"]]
    return c


def _flat(s: str) -> str:
    return " ".join(w for w in s.split() if w != "│")


class TestSchema:
    def test_the_kind_and_its_sizing_fields(self, rgd):
        schema = rgd["spec"]["schema"]
        assert (schema["kind"], schema["apiVersion"]) == ("MultiNodeEndpoint", "v1alpha1")
        spec = schema["spec"]
        assert spec["nodes"] == "integer | default=2 minimum=2 maximum=8"
        assert spec["gpuCount"] == "integer | default=8 minimum=1 maximum=8"
        assert spec["replicas"] == "integer | default=1 minimum=1 maximum=3"
        assert spec["efaPerNode"] == "integer | default=0 minimum=0 maximum=32"

    def test_the_other_tiers_fields_mean_the_same_here(self, rgd):
        spec = rgd["spec"]["schema"]["spec"]
        tier = yaml.safe_load(VLLM_RGD.read_text(encoding="utf-8"))["spec"]["schema"]["spec"]
        for field in ("model", "image", "vllmImage", "expertParallel", "quantization", "kvCacheDtype",
                      "reasoningParser", "streamFromCache", "toolCallParser", "extraArgs", "extraEnv",
                      "instanceType", "maxModelLen", "minVramPerGpuGiB", "tensorParallelSize"):
            assert spec[field] == tier[field], field

    def test_status_reports_ready_groups(self, rgd):
        status = rgd["spec"]["schema"]["status"]
        assert "lws.status.?readyReplicas.orValue(0) > 0" in status["ready"]
        assert status["availableReplicas"] == "${lws.status.?readyReplicas.orValue(0)}"
        assert _res(rgd, "lws")["readyWhen"] == ["${lws.status.?readyReplicas.orValue(0) > 0}"]


class TestGroup:
    def test_one_pod_per_node_recreated_as_a_unit_after_start(self, rgd):
        lws = _res(rgd, "lws")["template"]
        assert (lws["apiVersion"], lws["kind"]) == ("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet")
        assert lws["spec"]["replicas"] == "${schema.spec.replicas}"
        lwt = lws["spec"]["leaderWorkerTemplate"]
        assert lwt["size"] == "${schema.spec.nodes}"
        assert lwt["restartPolicy"] == "RecreateGroupAfterStart"

    def test_the_service_does_not_take_the_name_of_the_groups_headless_service(self, rgd):
        # LWS creates a headless Service named after the LeaderWorkerSet; pod
        # DNS (LWS_LEADER_ADDRESS) depends on it. Found on dev: a Service of
        # the same name made LWS fail to create it, and the workers could not
        # resolve the leader.
        lws_name = _res(rgd, "lws")["template"]["metadata"]["name"]
        assert _res(rgd, "service")["template"]["metadata"]["name"] != lws_name

    def test_a_group_stays_in_one_zone(self, rgd):
        ann = _res(rgd, "lws")["template"]["metadata"]["annotations"]
        assert ann["leaderworkerset.sigs.k8s.io/exclusive-topology"] == "topology.kubernetes.io/zone"

    def test_the_service_reaches_the_leader_only(self, rgd):
        svc = _res(rgd, "service")["template"]
        assert svc["metadata"]["name"] == "${schema.metadata.name}-mn-api"
        assert svc["spec"]["selector"] == {"leaderworkerset.sigs.k8s.io/name": "${schema.metadata.name}-mn",
                                           "leaderworkerset.sigs.k8s.io/worker-index": "0"}
        assert svc["spec"]["ports"][0]["port"] == 8000


class TestVllm:
    MULTINODE = ('"--nnodes", string(schema.spec.nodes), "--node-rank", "$(LWS_WORKER_INDEX)", '
                 '"--master-addr", "$(LWS_LEADER_ADDRESS)"')

    @pytest.mark.parametrize("role", ["leader", "worker"])
    def test_every_pod_runs_the_same_engine_with_its_rank(self, rgd, role):
        c = _vllm(_pod(rgd, role))
        args = _flat(c["args"])
        assert args.startswith("${[" + MODEL_PATH_EXPR + ",")
        assert self.MULTINODE in args
        assert ('"--tensor-parallel-size", string(schema.spec.tensorParallelSize > 0 ? '
                'schema.spec.tensorParallelSize : schema.spec.gpuCount)') in args
        assert ('"--pipeline-parallel-size", string(schema.spec.pipelineParallelSize > 0 ? '
                'schema.spec.pipelineParallelSize : schema.spec.nodes)') in args
        for piece in [p for p in LAYOUT_PIECES if "data-parallel" not in p] + [LOAD_FORMAT_PIECE]:
            assert piece in args, piece
        assert args.rstrip("}").endswith("+ schema.spec.?extraArgs.orValue([])")
        assert c["image"] == IMAGE_EXPR

    def test_only_the_workers_are_headless(self, rgd):
        assert '+ ["--headless"]' in _flat(_vllm(_pod(rgd, "worker"))["args"])
        assert "--headless" not in _vllm(_pod(rgd, "leader"))["args"]

    def test_only_the_leader_has_a_readiness_probe(self, rgd):
        assert _vllm(_pod(rgd, "leader"))["readinessProbe"]["httpGet"] == {"path": "/health", "port": 8000}
        assert "readinessProbe" not in _vllm(_pod(rgd, "worker"))

    @pytest.mark.parametrize("role", ["leader", "worker"])
    def test_efa_is_requested_only_when_asked_for(self, rgd, role):
        res = _vllm(_pod(rgd, role))["resources"]
        for side in ("requests", "limits"):
            expr = res[side]
            assert expr.startswith("${schema.spec.efaPerNode > 0 ? ")
            with_efa, without = expr[len("${schema.spec.efaPerNode > 0 ? "):].rstrip("}").split(" : ", 1)
            assert '"vpc.amazonaws.com/efa": string(schema.spec.efaPerNode)' in with_efa
            assert "vpc.amazonaws.com/efa" not in without
            for both in ('"nvidia.com/gpu": string(schema.spec.gpuCount)', '"cpu": schema.spec.workerCpu',
                         '"memory": schema.spec.workerMemory'):
                assert both in with_efa and both in without

    @pytest.mark.parametrize("role", ["leader", "worker"])
    def test_efa_can_register_memory(self, rgd, role):
        c = _vllm(_pod(rgd, role))
        assert "IPC_LOCK" in c["securityContext"]["capabilities"]["add"]
        env = {e["name"]: e for e in c["env"]}
        assert env["FI_EFA_USE_HUGE_PAGE"]["value"] == "0", "no hugepages are requested"

    @pytest.mark.parametrize("role", ["leader", "worker"])
    def test_nccl_uses_efa_between_the_nodes(self, rgd, role):
        # Without NCCL_NET_PLUGIN, NCCL looks for libnccl-net.so on the library
        # path, misses the image's aws-ofi-nccl and runs over TCP sockets.
        env = {e["name"]: e for e in _vllm(_pod(rgd, role))["env"]}
        assert env["NCCL_NET_PLUGIN"]["value"] == (
            "${schema.spec.efaPerNode > 0 ? '/opt/amazon/ofi-nccl/lib/libnccl-net-ofi.so' : ''}")
        assert env["FI_PROVIDER"]["value"] == "efa"

    @pytest.mark.parametrize("role", ["leader", "worker"])
    def test_placement_weights_and_identity_are_as_in_the_vllm_tier(self, rgd, role):
        pod = _pod(rgd, role)
        tier = yaml.safe_load(VLLM_RGD.read_text(encoding="utf-8"))
        tier_pod = _res(tier, "vllmdeployment")["template"]["spec"]["template"]["spec"]
        assert pod["serviceAccountName"] == "inference-worker"
        assert pod["tolerations"] == tier_pod["tolerations"]
        # The vLLM tier's selector also reads `shared` (GPU time-slicing), which a
        # multi-node model never uses and this kind does not have.
        # With EFA it also asks for a node launched with EFA (tests/test_efa_nodes.py);
        # without, the selector is the vLLM tier's (minus `shared`).
        assert pod["nodeSelector"] == (
            '${schema.spec.efaPerNode > 0 ? (schema.spec.?instanceType.orValue("") != "" ? '
            '{"workload-type": "gpu-inference", "node.kubernetes.io/instance-type": schema.spec.?instanceType.orValue(""), '
            '"ai-platform/efa": "present"} : {"workload-type": "gpu-inference", "ai-platform/efa": "present"}) : '
            '(schema.spec.?instanceType.orValue("") != "" ? {"workload-type": "gpu-inference", '
            '"node.kubernetes.io/instance-type": schema.spec.?instanceType.orValue("")} : '
            '{"workload-type": "gpu-inference"})}')
        assert pod["affinity"] == tier_pod["affinity"]
        assert pod["initContainers"] == tier_pod["initContainers"], "same weight cache sync"
        assert {v["name"] for v in pod["volumes"]} >= {"hf-cache", "shm"}

    def test_both_roles_are_the_same_pod_but_for_rank_and_probe(self, rgd):
        leader, worker = _pod(rgd, "leader"), _pod(rgd, "worker")
        for key in ("serviceAccountName", "initContainers", "volumes", "nodeSelector", "tolerations", "affinity"):
            assert leader[key] == worker[key], key
        lc, wc = _vllm(leader), _vllm(worker)
        for key in ("image", "env", "envFrom", "resources", "securityContext", "volumeMounts"):
            assert lc[key] == wc[key], key


class TestIntegration:
    def test_litellm_sync_registers_it_at_its_leader(self, sync):  # noqa: F811
        assert sync.SERVING_KINDS["multinodeendpoints"] == "http://{name}-mn-api.{ns}.svc.cluster.local:8000/v1"
        assert sync.KIND_NAME["multinodeendpoints"] == "MultiNodeEndpoint"

    @pytest.mark.parametrize("path, role", [
        ("platform/services/litellm-sync/rbac.yaml", "litellm-sync"),
        ("platform/config/rbac/team-developer.yaml", "team-developer"),
        ("platform/services/cluster-dashboard/manifests.yaml", None),
        ("platform/services/cluster-dashboard/pha-rbac.yaml", None),
    ])
    def test_every_role_that_reads_the_serving_kinds_reads_it(self, path, role):
        docs = [d for d in yaml.safe_load_all((ROOT / path).read_text(encoding="utf-8")) if d]
        rules = [r for d in docs if d.get("kind") in ("ClusterRole", "Role")
                 and (role is None or d["metadata"]["name"] == role) for r in d.get("rules", [])]
        kro = [r for r in rules if "kro.run" in r.get("apiGroups", []) and "vllmendpoints" in r.get("resources", [])]
        assert kro and all("multinodeendpoints" in r["resources"] for r in kro), path

    def test_argo_cd_may_create_it_in_inference(self):
        text = (ROOT / "argocd/bootstrap/templates/projects.yaml").read_text(encoding="utf-8")
        assert re.search(r"- group: kro\.run\n\s+kind: MultiNodeEndpoint", text)

    def test_the_dashboard_and_the_health_agent_know_it(self):
        # The serving kinds live in endpoints.py (models.py re-exports them).
        models = (ROOT / "platform/services/cluster-dashboard/scripts/dashboard/endpoints.py").read_text(
            encoding="utf-8")
        assert '("multinodeendpoints", "multi-node")' in models
        watch = (ROOT / "platform/services/cluster-dashboard/scripts/pha/watch.py").read_text(encoding="utf-8")
        assert '("multinodeendpoints", "MultiNodeEndpoint", triggers.stuck_vllm)' in watch

    def test_ci_skips_its_schema_like_the_other_kinds(self):
        ci = (ROOT / ".github/workflows/ci.yaml").read_text(encoding="utf-8")
        skip = re.search(r"-skip '([^']+)'", ci).group(1).split(",")
        assert "MultiNodeEndpoint" in skip


class TestPlatformApps:
    def _elements(self) -> dict:
        text = (ROOT / "argocd/bootstrap/templates/platform.yaml").read_text(encoding="utf-8")
        body = text.split("elements:", 1)[1].split("  template:", 1)[0]
        return {e["name"]: e for e in yaml.safe_load(body)}

    def test_the_leaderworkerset_controller_is_installed(self):
        lws = self._elements()["lws"]
        assert (lws["type"], lws["chart"], lws["chartRepo"], lws["namespace"]) == (
            "helm", "lws", "registry.k8s.io/lws/charts", "lws-system")
        assert re.fullmatch(r"v\d+\.\d+\.\d+", lws["chartVersion"])
        secret = yaml.safe_load((ROOT / "platform/config/lws-chart-repo.yaml").read_text(encoding="utf-8"))
        assert secret["stringData"] == {"name": "lws-charts", "url": "registry.k8s.io/lws/charts",
                                        "type": "helm", "enableOCI": "true"}
        assert secret["metadata"]["labels"]["argocd.argoproj.io/secret-type"] == "repository"
        assert secret["metadata"]["namespace"] == "argocd"

    def test_the_efa_device_plugin_is_installed_and_reaches_gpu_nodes(self):
        efa = self._elements()["efa-device-plugin"]
        assert (efa["type"], efa["chart"], efa["chartRepo"], efa["namespace"]) == (
            "helm", "aws-efa-k8s-device-plugin", "https://aws.github.io/eks-charts", "kube-system")
        values = yaml.safe_load((ROOT / efa["valuesPath"]).read_text(encoding="utf-8"))
        assert {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"} in values["tolerations"]


class TestDashboard:
    def test_a_group_counts_all_its_nodes_gpus(self):
        from dashboard.models import normalize_endpoint
        ep = {"metadata": {"name": "big", "creationTimestamp": "2026-12-01T00:00:00Z"},
              "spec": {"model": "org/big", "nodes": 2, "gpuCount": 8, "replicas": 1},
              "status": {"ready": "True", "availableReplicas": 1}}
        rec = normalize_endpoint(ep, "multi-node")
        assert (rec["gpuCount"], rec["tp"], rec["pp"], rec["replicas"], rec["ready"]) == (16, 8, 2, 1, "True")
        assert rec["nodes"] == 2

    def test_an_explicit_layout_is_kept(self):
        from dashboard.models import normalize_endpoint
        ep = {"metadata": {"name": "big", "creationTimestamp": "2026-12-01T00:00:00Z"},
              "spec": {"model": "org/big", "nodes": 4, "gpuCount": 4, "tensorParallelSize": 8, "pipelineParallelSize": 2},
              "status": {}}
        rec = normalize_endpoint(ep, "multi-node")
        assert (rec["gpuCount"], rec["tp"], rec["pp"]) == (16, 8, 2)

    def test_the_model_list_names_the_group(self):
        from dashboard.models import gpu_label, normalize_endpoint
        ep = {"metadata": {"name": "big", "creationTimestamp": "2026-12-01T00:00:00Z"},
              "spec": {"model": "org/big", "nodes": 2, "gpuCount": 8}, "status": {}}
        assert gpu_label(normalize_endpoint(ep, "multi-node")) == "2 nodes × 8 GPU (TP8 × PP2)"
        assert gpu_label(normalize_endpoint({**ep, "spec": {"model": "m", "gpuCount": 4}}, "vllm")) == "4×GPU"

    def test_the_ui_has_a_label_for_the_tier(self):
        html = (ROOT / "platform/services/cluster-dashboard/cluster-topology.html").read_text(encoding="utf-8")
        assert "'multi-node': ['vLLM multi-node'" in html

    def test_the_cost_counts_every_node_of_the_group(self):
        from dashboard.cost import model_cost
        pods = [{"namespace": "inference", "name": "big-mn-0", "node": "a", "gpu": 1},
                {"namespace": "inference", "name": "big-mn-0-1", "node": "b", "gpu": 1}]
        nodes = {"a": {"gpu": 1, "hourly": 2.0}, "b": {"gpu": 1, "hourly": 2.0}}
        assert model_cost("big", pods, nodes) == 4.0
