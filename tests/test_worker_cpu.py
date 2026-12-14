"""new-model gives a multi-GPU model the CPU its vLLM processes need.

The serving kinds cap the model's container at `workerCpu` (requests =
limits), and new-model never set it: every model got its kind's default, 4
cores on VLLMEndpoint, 8 on the llm-d kinds, whatever the node. vLLM on
several GPUs keeps one process per GPU, one engine core per data-parallel
rank and a front end busy at once. Ergo on 8 H200s (TP4 x DP2, 11 busy
processes) was throttled: 30 tok/s for one user with 4 cores, 56.6 with 8,
throttled in 38% of its CPU periods even then (Stockholm, 2026-12-05/06), on a
node with 192 vCPUs.

new-model now writes `workerCpu` when the model needs more than its kind's
default: a core per busy process, a multiple of 4, at most what the node can
give one pod. A model that needs no more (one or two GPUs) is written as
before. Calibration: with 32 cores Ergo was no faster than with 8, and used
19-20 of them spinning; 8 cores for 11 processes (0.73 each) was enough.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from recommend_instance import catalog, cli, cpu
from test_recommender_flags_honoured import _manifest, bf16_ergo, ergo, llama

ROOT = Path(__file__).resolve().parents[1]
INSTANCE = {i.name: i for i in catalog.INSTANCES}
STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv, spec):
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: spec)
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "us-east-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "static catalog"))
        try:
            code = cli.main([spec.model_id, *argv, "--show-manifest"])
        except SystemExit as e:
            out, err = capsys.readouterr()
            return (e.code, out, err) if isinstance(e.code, int) else (1, out, err + str(e.code))
        out, err = capsys.readouterr()
        return code, out, err

    return run


class TestRule:
    @pytest.mark.parametrize("gpus, dp, busy", [(1, 1, 2), (2, 1, 4), (4, 1, 6), (8, 1, 10), (8, 2, 11)])
    def test_busy_processes(self, gpus, dp, busy):
        assert cpu.busy_processes(gpus, dp) == busy

    @pytest.mark.parametrize("kind, gpus, dp, want", [
        ("VLLMEndpoint", 1, 1, None),          # 4 cores, the default
        ("VLLMEndpoint", 2, 1, None),
        ("VLLMEndpoint", 4, 1, 8),
        ("LLMDEndpoint", 4, 1, None),          # 8 cores, the default
        ("VLLMEndpoint", 8, 1, 12),
        ("LLMDEndpoint", 8, 2, 12),            # Ergo's H200 layout
        ("MultiNodeEndpoint", 8, 1, None),     # 16 cores, the default
    ])
    def test_cores_on_a_big_node(self, kind, gpus, dp, want):
        assert cpu.worker_cpu(kind, gpus, dp, vcpu=192) == want

    def test_never_more_than_the_node_gives_one_pod(self):
        # 8 GPUs want 12 cores; a node of 12 vCPUs can give a pod 10
        assert cpu.worker_cpu("VLLMEndpoint", 8, 1, vcpu=12) == 10
        # and never less than the kind's default: nothing is written then
        assert cpu.worker_cpu("LLMDEndpoint", 8, 1, vcpu=8) is None

    @pytest.mark.parametrize("rgd, kind", [("vllm-endpoint", "VLLMEndpoint"), ("llmd-endpoint", "LLMDEndpoint"),
                                           ("llmd-disagg-endpoint", "LLMDDisaggEndpoint"),
                                           ("multinode-endpoint", "MultiNodeEndpoint")])
    def test_the_defaults_are_the_kinds_own(self, rgd, kind):
        doc = yaml.safe_load((ROOT / f"platform/config/kro/{rgd}.yaml").read_text(encoding="utf-8"))
        field = doc["spec"]["schema"]["spec"]["workerCpu"].replace(" ", "")
        assert f"default={cpu.KIND_DEFAULT_CPU[kind]}" in field


class TestManifest:
    def test_ergo_on_h200_gets_12_cores(self, new_model):
        code, out, err = new_model(["--instance-type", "p5en.48xlarge"], ergo())
        assert code == 0, out + err
        spec = _manifest(out)["spec"]
        assert spec["dataParallelSize"] == 2 and spec["workerCpu"] == "12"
        assert "8 GPU workers" in out and "2 engine cores" in out

    def test_a_one_gpu_model_is_written_as_before(self, new_model):
        code, out, err = new_model([], llama(8e9))
        assert code == 0, out + err
        assert "workerCpu" not in _manifest(out)["spec"]

    def test_the_llm_d_tier_too(self, new_model):
        code, out, err = new_model(["--instance-type", "p5en.48xlarge", "--min-replicas", "0"], ergo())
        assert code == 0, out + err
        m = _manifest(out)
        assert m["kind"] == "LLMDEndpoint" and m["spec"]["workerCpu"] == "12"

    def test_a_group_of_nodes_per_node(self, new_model):
        code, out, err = new_model([], bf16_ergo())
        assert code == 0, out + err
        m = _manifest(out)
        assert m["kind"] == "MultiNodeEndpoint"
        per_node = m["spec"]["gpuCount"]
        want = cpu.worker_cpu("MultiNodeEndpoint", per_node, 1, INSTANCE[m["spec"]["instanceType"]].vcpu)
        assert m["spec"].get("workerCpu") == (str(want) if want else None)

    def test_worker_cpu_can_be_set(self, new_model):
        code, out, err = new_model(["--instance-type", "p5en.48xlarge", "--worker-cpu", "48"], ergo())
        assert code == 0, out + err
        assert _manifest(out)["spec"]["workerCpu"] == "48"
