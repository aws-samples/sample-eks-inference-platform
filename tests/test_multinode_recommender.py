"""new-model writes a MultiNodeEndpoint when one node is too small.

- Automatically, when no single instance type fits the model: the cheapest
  group of 2 to 8 identical nodes of an EFA-capable type that fits.
- On request with --nodes N (2 to 8), e.g. to test the multi-node path with a
  small model.
- The layout is tensor parallel over a node's GPUs and pipeline parallel over
  the nodes; every node of a group is the same type (instanceType is pinned);
  efaPerNode is that type's EFA interface count (from EC2).
"""
from __future__ import annotations

import re

import pytest

from recommend_instance import catalog, cli
from recommend_instance.model import ModelSpec
from new_model_output import manifest as _show_manifest, manifest_text as _show_manifest_text  # noqa: E402,F401
from ergo_build import ERGO_BUILD  # noqa: E402

STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}


def bf16_ergo() -> ModelSpec:
    # Amazon-FMR/Ergo-bf16: 2.22 TB, larger than any node.
    return ModelSpec(model_id="Amazon-FMR/Ergo-bf16", params=1_105_550_933_760, num_layers=64, hidden_size=8192,
                     num_heads=64, num_kv_heads=8, head_dim=128, vocab_size=262144, max_position=1048576,
                     architecture="ErgoForCausalLM", is_moe=True, num_experts=256, active_experts=8)


def qwen_small() -> ModelSpec:
    return ModelSpec(model_id="Qwen/Qwen2.5-0.5B-Instruct", params=494_032_768, num_layers=24, hidden_size=896,
                     num_heads=14, num_kv_heads=2, head_dim=64, vocab_size=151936, max_position=32768,
                     architecture="Qwen2ForCausalLM")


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


def _manifest(out: str) -> dict:
    return _show_manifest(out)


class TestCatalog:
    @pytest.mark.parametrize("name, efa", [
        # EC2 DescribeInstanceTypes, 2026-12-03.
        ("g6.8xlarge", 1), ("g6.12xlarge", 1), ("g6e.48xlarge", 4), ("p4de.24xlarge", 4), ("p5.48xlarge", 32),
        ("p5en.48xlarge", 16), ("p5e.48xlarge", 32), ("p6-b200.48xlarge", 8), ("p6-b300.48xlarge", 16),
        ("g6e.8xlarge", 1), ("g6.xlarge", 0), ("g6e.4xlarge", 0),
    ])
    def test_efa_interfaces_per_type(self, name, efa):
        inst = next(i for i in catalog.INSTANCES if i.name == name)
        assert catalog.efa_interfaces(inst) == efa

    def test_g6_8xlarge_is_known(self):
        g6 = next(i for i in catalog.INSTANCES if i.name == "g6.8xlarge")
        assert (g6.gpu, g6.num_gpus, g6.vcpu, g6.mem_gb) == ("L4", 1, 32, 128)


class TestAutomatic:
    def test_a_model_larger_than_any_node_gets_a_group_of_nodes(self, new_model):
        code, out, err = new_model([], bf16_ergo())
        assert code == 0, out + err
        spec = _manifest(out)["spec"]
        assert _manifest(out)["kind"] == "MultiNodeEndpoint"
        inst = next(i for i in catalog.INSTANCES if i.name == spec["instanceType"])
        assert 2 <= spec["nodes"] <= 4 and spec["gpuCount"] == inst.num_gpus
        assert spec["efaPerNode"] == catalog.efa_interfaces(inst) > 0
        assert "Fits no node" not in out
        assert re.search(rf"{spec['nodes']}× {re.escape(inst.name)}", out)

    def test_the_cheapest_fitting_group_is_chosen(self, new_model):
        _, out, _ = new_model([], bf16_ergo())
        spec = _manifest(out)["spec"]
        chosen = spec["nodes"] * STATIC_PRICES[spec["instanceType"]]
        for other in ("p5en.48xlarge", "p6-b200.48xlarge", "p6-b300.48xlarge"):
            for n in (2, 3, 4):
                if other == spec["instanceType"] and n == spec["nodes"]:
                    continue
                code, out2, _ = new_model(["--nodes", str(n), "--instance-type", other], bf16_ergo())
                if code == 0:
                    assert chosen <= n * STATIC_PRICES[other] + 1e-6, (other, n)

    def test_a_model_too_large_even_for_four_nodes_is_reported(self, new_model):
        huge = bf16_ergo()
        huge.params = int(20e12)
        code, out, _ = new_model([], huge)
        from recommend_instance.multinode import MAX_NODES
        assert "Fits no node" in out and f"up to {MAX_NODES} nodes" in out


class TestForced:
    def test_nodes_spreads_a_small_model_over_cheap_efa_nodes(self, new_model):
        code, out, err = new_model(["--nodes", "2", "--instance-type", "g6.8xlarge"], qwen_small())
        assert code == 0, out + err
        m = _manifest(out)
        assert m["kind"] == "MultiNodeEndpoint" and m["metadata"]["namespace"] == "inference"
        spec = m["spec"]
        assert (spec["nodes"], spec["gpuCount"], spec["instanceType"], spec["efaPerNode"]) == (2, 1, "g6.8xlarge", 1)
        assert "tensorParallelSize" not in spec and "pipelineParallelSize" not in spec, "the defaults: TP=GPUs, PP=nodes"

    def test_without_a_type_the_cheapest_efa_type_is_used(self, new_model):
        _, out, _ = new_model(["--nodes", "2"], qwen_small())
        assert _manifest(out)["spec"]["instanceType"] == "g6.8xlarge"

    @pytest.mark.parametrize("argv, why", [
        (["--nodes", "1"], "2 to 8"), (["--nodes", "9"], "2 to 8"),
        (["--nodes", "2", "--instance-type", "g6.xlarge"], "EFA"),
        (["--nodes", "2", "--tier", "llm-d"], "llm-d"),
    ])
    def test_what_cannot_be_served_on_several_nodes_is_refused(self, new_model, argv, why):
        code, _, err = new_model(argv, qwen_small())
        assert code != 0 and why in err

    def test_the_manifest_goes_where_argo_cd_syncs_models(self):
        from recommend_instance.paths import KIND_DIR
        assert KIND_DIR["MultiNodeEndpoint"] == "workloads/models/inference"

    def test_the_recipe_and_the_image_flag_apply(self, new_model):
        _, out, _ = new_model(["--nodes", "2", "--instance-type", "p6-b300.48xlarge"], bf16_ergo())
        spec = _manifest(out)["spec"]
        assert spec["image"] == f"vllm/vllm-openai:amazon-fmr-ergo@{ERGO_BUILD}" and spec["expertParallel"] is True
        assert (spec["toolCallParser"], spec["reasoningParser"]) == ("ergo", "ergo")
        _, out, _ = new_model(["--nodes", "2", "--instance-type", "p6-b300.48xlarge", "--vllm-image",
                               "example.com/v:1"], bf16_ergo())
        assert _manifest(out)["spec"]["image"] == "example.com/v:1"


class TestWeights:
    def test_a_group_off_gpu_large_that_downloads_is_warned_about_its_disk(self, new_model):
        _, out, _ = new_model(["--nodes", "4", "--instance-type", "g7e.48xlarge"], bf16_ergo())
        text = " ".join(w for w in out.split() if w != "│")        # warnings wrap at 100 columns
        assert "gpu_node_volume_size_gib" in text and "./platformctl cache-model Amazon-FMR/Ergo-bf16" in text

    def test_a_group_on_gpu_large_stages_on_local_nvme(self, new_model):
        _, out, _ = new_model(["--nodes", "2", "--instance-type", "p6-b300.48xlarge"], bf16_ergo())
        assert "gpu_node_volume_size_gib" not in out and "local NVMe" in out

    def test_a_streamed_group_needs_no_staging(self, new_model, monkeypatch):
        from recommend_instance import cache
        monkeypatch.setattr(cache, "weights_cached", lambda b, m, client=None: True)
        monkeypatch.setenv(cache.BUCKET_ENV, "my-cache")
        _, out, _ = new_model(["--nodes", "4", "--instance-type", "g7e.48xlarge"], bf16_ergo())
        assert _manifest(out)["spec"]["streamFromCache"] is True
        assert "hfCacheSize" not in _manifest(out)["spec"] and "gpu_node_volume_size_gib" not in out

    def test_a_small_checkpoint_gets_no_disk_warning(self, new_model):
        _, out, _ = new_model(["--nodes", "2", "--instance-type", "g6.8xlarge"], qwen_small())
        assert "gpu_node_volume_size_gib" not in out


def test_a_large_group_gets_an_hour_to_start(new_model):
    from recommend_instance import cache
    _, out, _ = new_model(["--nodes", "2", "--instance-type", "p6-b300.48xlarge"], bf16_ergo())
    env = _manifest(out)["spec"]["extraEnv"]
    assert env[cache.ENGINE_READY_TIMEOUT_ENV] == str(cache.ENGINE_READY_TIMEOUT_S)


def test_the_recipes_environment_goes_into_the_manifest(new_model):
    # The recipe's own env, without the CUDA compat path: the official build's
    # CUDA 13.0 is what the nodes' driver 580 serves (image_check.py).
    _, out, _ = new_model(["--nodes", "2", "--instance-type", "p6-b300.48xlarge"], bf16_ergo())
    env = _manifest(out)["spec"]["extraEnv"]
    assert env["VLLM_USE_RUST_FRONTEND"] == "1" and "LD_LIBRARY_PATH" not in env



def test_recipe_flags_do_not_repeat_the_fields_a_multinode_manifest_sets(new_model, monkeypatch):
    """A recipe's --kv-cache-dtype must not repeat the kvCacheDtype field the
    manifest sets (review, 2026-12-05): vLLM would get the flag twice."""
    from recommend_instance import vllm_recipes
    doc = {"meta": {"date_updated": "2026-12-01", "hardware": {}},
           "model": {"base_args": ["--kv-cache-dtype", "nvfp4", "--enable-prefix-caching"]},
           "features": {}, "opt_in_features": [], "presets": {}, "hardware_overrides": {}}
    monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: doc)
    code, out, err = new_model(["--nodes", "2", "--instance-type", "g6.8xlarge", "--kv-quant", "fp8"], qwen_small())
    assert code == 0, out + err
    spec = _manifest(out)["spec"]
    assert spec["kvCacheDtype"] == "fp8"
    assert "--kv-cache-dtype" not in spec.get("extraArgs", [])
    assert "--enable-prefix-caching" in spec["extraArgs"]
