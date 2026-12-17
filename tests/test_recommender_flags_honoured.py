"""new-model honours every flag it is given, or refuses it; it never drops one.

Found by an adversarial review of the recommender (2026-12-03):
- an explicit --tp wins over a recipe's documented layout;
- the multi-node path (automatic or --nodes) refuses --tier llm-d*,
  --min-replicas and --tp, honours --worker-memory and flags --max-price;
- a raw --extra-arg for a flag a field already sets (in either `--a=1` or
  `--a 1` form) replaces the field instead of duplicating the flag;
- sizing equals serving: --quant fp32 on an unquantized checkpoint and the
  int4 hint are marked as what-ifs, also in --json;
- the region list failing is said, not silent.
"""
from __future__ import annotations

import json

import pytest

from recommend_instance import catalog, cli, pricing
from recommend_instance.model import ModelSpec
from new_model_output import manifest as _show_manifest, manifest_text as _show_manifest_text  # noqa: E402,F401

STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}


def ergo(params: int = 300_000_000_000) -> ModelSpec:
    return ModelSpec(model_id="Amazon-FMR/Ergo", params=params, num_layers=64, hidden_size=8192,
                     num_heads=64, num_kv_heads=8, head_dim=128, vocab_size=262144, max_position=1048576,
                     architecture="ErgoForCausalLM", is_moe=True, num_experts=256, active_experts=8)


def bf16_ergo() -> ModelSpec:
    return ergo(params=1_105_550_933_760)


def llama(params: float = 8e9) -> ModelSpec:
    return ModelSpec(model_id="org/llama", params=int(params), num_layers=80, hidden_size=8192, num_heads=64,
                     num_kv_heads=8, head_dim=128, vocab_size=128256, max_position=131072,
                     architecture="LlamaForCausalLM")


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


class TestExplicitTp:
    def test_an_explicit_tp_wins_over_the_recipes_layout(self, new_model):
        code, out, err = new_model(["--tp", "8", "--instance-type", "p5en.48xlarge"], ergo())
        assert code == 0, out + err
        spec = _manifest(out)["spec"]
        assert spec["tensorParallelSize"] == 8 and "dataParallelSize" not in spec

    def test_without_tp_the_recipes_layout_applies(self, new_model):
        _, out, _ = new_model(["--instance-type", "p5en.48xlarge"], ergo())
        spec = _manifest(out)["spec"]
        assert spec["tensorParallelSize"] == 8 and "dataParallelSize" not in spec   # the H200 page


class TestMultiNodeFlags:
    @pytest.mark.parametrize("argv, why", [
        (["--tier", "llm-d"], "llm-d"),
        (["--tier", "llm-d-disagg"], "llm-d"),
        (["--min-replicas", "0"], "--min-replicas"),
        (["--tp", "4"], "--tp"),
    ])
    def test_the_automatic_fallback_refuses_what_it_cannot_honour(self, new_model, argv, why):
        code, out, err = new_model(argv, bf16_ergo())
        assert code != 0 and why in err and "MultiNodeEndpoint" not in out

    @pytest.mark.parametrize("argv", [["--min-replicas", "0"], ["--tp", "4"]])
    def test_nodes_refuses_them_too(self, new_model, argv):
        code, _, _ = new_model(["--nodes", "2", *argv], llama(5e8))
        assert code != 0

    def test_worker_memory_is_honoured(self, new_model):
        _, out, _ = new_model(["--nodes", "2", "--worker-memory", "200Gi"], llama(5e8))
        assert _manifest(out)["spec"]["workerMemory"] == "200Gi"

    def test_over_max_price_is_flagged(self, new_model):
        _, out, _ = new_model(["--max-price", "5"], bf16_ergo())
        assert _manifest(out)["kind"] == "MultiNodeEndpoint" and "exceeds --max-price" in " ".join(w for w in out.split() if w != "│")

    def test_json_names_the_kind(self, new_model):
        _, out, _ = new_model(["--json"], bf16_ergo())
        doc = json.loads(out)
        assert doc["serving"]["kind"] == "MultiNodeEndpoint" and doc["request"]["deploy_problem"] is None


class TestRawFlagsReplaceFields:
    @pytest.mark.parametrize("argv, field", [
        (["--kv-quant", "fp8", "--extra-arg=--kv-cache-dtype=fp8"], "kvCacheDtype"),
        (["--extra-arg=--reasoning-parser", "--extra-arg=foo"], "reasoningParser"),
        (["--extra-arg=--enable-expert-parallel"], "expertParallel"),
    ])
    def test_one_node(self, new_model, argv, field):
        code, out, err = new_model(["--instance-type", "p5en.48xlarge", *argv], ergo())
        assert code == 0, out + err
        assert field not in _manifest(out)["spec"]

    def test_several_nodes(self, new_model):
        _, out, _ = new_model(["--nodes", "2", "--instance-type", "p6-b300.48xlarge",
                               "--extra-arg=--reasoning-parser=foo"], bf16_ergo())
        spec = _manifest(out)["spec"]
        assert "reasoningParser" not in spec and spec["extraArgs"].count("--reasoning-parser=foo") == 1

    def test_the_recipes_raw_flag_yields_to_the_users_in_either_form(self, new_model):
        _, out, _ = new_model(["--instance-type", "p5en.48xlarge", "--extra-arg=--tool-strict-level=all"], ergo())
        extra = _manifest(out)["spec"]["extraArgs"]
        assert extra[0] == "--tool-strict-level=all"
        assert "--tool-strict-level" not in extra and "function" not in extra, "the recipe's own yields"

    def test_expert_parallel_is_not_set_on_one_gpu(self):
        from recommend_instance.render import build_endpoint_yaml
        from recommend_instance.recommend import find_options
        from recommend_instance.vram import estimate_vram
        import argparse
        spec = ergo(params=int(1e9))
        vram = estimate_vram(spec, "bf16", "fp16", 4096, 1, 1)
        opts = find_options(total_need_gb=vram.total_gb, num_heads=spec.num_heads, tp_pin=None,
                            require_in_cluster=False, safety_margin=0.1, prices=STATIC_PRICES,
                            max_price=1e12, model=spec, weight_q="bf16", kv_q="fp16", users=1)
        one = next(o for o in opts if o.total_gpus == 1)
        args = argparse.Namespace(quant="bf16", kv_quant="fp16", seq=4096, tp=None, extra_arg=None,
                                  tool_call_parser=None, vllm_image=None, worker_memory=None,
                                  stream_from_cache=False, min_replicas=None, users=1, tier="vllm")
        _, _, body, _ = build_endpoint_yaml("VLLMEndpoint", spec, vram, one, args, None)
        assert "expertParallel" not in body


class TestWhatIfs:
    def test_fp32_on_an_unquantized_checkpoint_is_not_deployable(self, new_model):
        code, _, err = new_model(["--quant", "fp32", "--deploy", "--yes"], llama())
        assert code == 1 and "what-if" in err

    def test_the_json_marks_a_what_if(self, new_model):
        _, out, _ = new_model(["--quant", "int4", "--json"], llama())
        assert "int4" in json.loads(out)["request"]["deploy_problem"]

    def test_the_int4_hint_says_it_needs_an_int4_checkpoint(self, new_model):
        _, out, _ = new_model([], llama(140e9))
        # The tip names the checkpoint it needs, not a flag that does nothing without one.
        text = " ".join(w for w in out.split() if w != "│")
        assert "cheaper:" in text and "int4 checkpoint of this model" in text


class TestRegionList:
    def test_a_failure_is_said(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

        class Failing:
            def describe_instance_type_offerings(self, **_kw):
                raise RuntimeError("AccessDenied")

        assert pricing.resolve_offerings("eu-north-1", refresh=True, verbose=False, client=Failing()) is None
        assert "ec2:DescribeInstanceTypeOfferings" in capsys.readouterr().err

    def test_a_region_offering_no_gpu_type_is_said(self, new_model, monkeypatch):
        monkeypatch.setattr(cli, "resolve_offerings", lambda *_: frozenset())
        _, out, _ = new_model([], llama())
        assert "offers none of the catalog's GPU instance types" in out


def test_no_alternatives_heading_over_an_empty_table(new_model, monkeypatch):
    # eu-north-1, 2026-12-03: of the types that hold Ergo, only p5en is offered.
    offered = frozenset(i.name for i in catalog.INSTANCES if i.name not in
                        {"p5e.48xlarge", "p6-b200.48xlarge", "p6-b300.48xlarge"})
    monkeypatch.setattr(cli, "resolve_offerings", lambda *_: offered)
    spec = ergo(params=1_105_550_933_760)
    spec.checkpoint_quant, spec.checkpoint_quant_method, spec.checkpoint_bytes = "mxfp4", "mxfp4", 625_993_710_592
    _, out, _ = new_model([], spec)
    assert "p5en.48xlarge" in out and "Alternatives" not in out
