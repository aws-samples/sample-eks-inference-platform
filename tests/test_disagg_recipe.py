"""The disaggregated tier uses the recipe's pd_cluster rendering.

recipes.vllm.ai renders a different command for prefill and decode: decode
can carry FULL_DECODE_ONLY CUDA graphs, another --max-num-seqs, another
parallel layout and other environment. new-model used to parse one generic
recipe and apply it to VLLMEndpoint, LLMDEndpoint and LLMDDisaggEndpoint
alike. These tests pin the role-specific path, that auto defaults to
VLLMEndpoint, and that disaggregation requires a PD recipe.
"""
from __future__ import annotations

import json

import pytest

from recommend_instance import catalog, cli, vllm_recipes
from recommend_instance.model import ModelSpec
from new_model_output import manifest as _show_manifest  # noqa: E402

MODEL_ID = "org/model"
BASE_DOC = {
    "hf_id": MODEL_ID,
    "meta": {},
    "recommended_command": {"hardware": "h200"},
    "model": {"model_id": MODEL_ID, "base_args": ["--trust-remote-code"], "base_env": {}},
    "features": {},
    "opt_in_features": [],
    "variants": {"default": {}},
    "hardware_overrides": {},
    "presets": {},
}
PD_DOC = {
    "strategy": "pd_cluster",
    "hardware": "h200",
    "env": {"COMMON_FROM_STRATEGY": "1"},
    "prefill": {
        "nodes": 1,
        "parallelism": "tep",
        "tp": 8,
        "dpSize": 1,
        "argv": ["vllm", "serve", MODEL_ID,
                 "--trust-remote-code", "--tensor-parallel-size", "8",
                 "--enable-expert-parallel", "--port", "8001",
                 "--kv-transfer-config", '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}',
                 "--max-num-seqs", "32"],
        "env": {"VLLM_USE_RUST_FRONTEND": "1", "NCCL_CUMEM_ENABLE": "1",
                "VLLM_NIXL_SIDE_CHANNEL_HOST": "$PREFILL_NODE_1", "CUDA_VISIBLE_DEVICES": "0,1,2,3"},
    },
    "decode": {
        "nodes": 1,
        "parallelism": "dep",
        "tp": 4,
        "dpSize": 2,
        "argv": ["vllm", "serve", MODEL_ID,
                 "--trust-remote-code", "--tensor-parallel-size", "4", "--data-parallel-size", "2",
                 "--enable-expert-parallel", "--port", "8002",
                 "--kv-transfer-config", '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}',
                 "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
                 "--max-num-seqs", "40"],
        "env": {"VLLM_USE_RUST_FRONTEND": "1", "NCCL_CUMEM_ENABLE": "1",
                "VLLM_NIXL_SIDE_CHANNEL_HOST": "$DECODE_NODE_1", "CUDA_VISIBLE_DEVICES": "4,5,6,7"},
    },
}
STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}


def model() -> ModelSpec:
    # A dense 70B model: fits an 8x H200, so the PD rendering is selected.
    return ModelSpec(model_id=MODEL_ID, params=int(70e9), num_layers=80, hidden_size=8192, num_heads=64,
                     num_kv_heads=8, head_dim=128, vocab_size=128256, max_position=131072,
                     architecture="LlamaForCausalLM")


@pytest.fixture
def fetch(monkeypatch):
    """The site's base recipe and its PD rendering; every other URL 404s."""
    seen = []

    def fake(url):
        seen.append(url)
        if url == f"{vllm_recipes.SITE}/{MODEL_ID}.json":
            return BASE_DOC
        if url == f"{vllm_recipes.SITE}/{MODEL_ID}/strategies/pd_cluster.json":
            return PD_DOC
        return None

    monkeypatch.setattr(vllm_recipes, "_fetch", fake)
    vllm_recipes.clear_cache()
    return seen


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv):
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _token: model())
        monkeypatch.setattr(cli, "detect_region", lambda explicit: explicit or "us-east-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_a: (dict(STATIC_PRICES), "static catalog"))
        try:
            code = cli.main([MODEL_ID, *argv, "--show-manifest"])
        except SystemExit as e:
            out, err = capsys.readouterr()
            return (e.code, out, err) if isinstance(e.code, int) else (1, out, err + str(e.code))
        out, err = capsys.readouterr()
        return code, out, err

    return run


def manifest(out: str) -> dict:
    return _show_manifest(out)


class TestThePdRendering:
    def test_roles_keep_their_own_args_and_layout(self, fetch):
        doc = vllm_recipes.disaggregated_from_json(PD_DOC, MODEL_ID)
        assert (doc.prefill.label, doc.decode.label) == ("TP8", "TP4 × DP2")
        assert doc.prefill_expert_parallel and doc.decode_expert_parallel
        assert doc.prefill.extra_args == ("--trust-remote-code", "--max-num-seqs", "32")
        assert doc.decode.extra_args == (
            "--trust-remote-code", "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
            "--max-num-seqs", "40")

    def test_platform_owned_flags_and_env_are_not_copied(self, fetch):
        doc = vllm_recipes.disaggregated_from_json(PD_DOC, MODEL_ID)
        args = doc.prefill.extra_args + doc.decode.extra_args
        assert "--tensor-parallel-size" not in args and "--data-parallel-size" not in args
        assert "--port" not in args and "--kv-transfer-config" not in args
        assert "--enable-expert-parallel" not in args
        assert dict(doc.prefill.env)["NCCL_CUMEM_ENABLE"] == "1"
        assert "VLLM_NIXL_SIDE_CHANNEL_HOST" not in dict(doc.prefill.env)
        assert "CUDA_VISIBLE_DEVICES" not in dict(doc.prefill.env)

    def test_the_default_hardwares_rendering_uses_the_legacy_path(self, fetch):
        assert vllm_recipes.lookup_disaggregated(MODEL_ID, "H200 141GB", "h200") is not None
        assert fetch[-1] == f"{vllm_recipes.SITE}/{MODEL_ID}/strategies/pd_cluster.json"

    def test_a_pd_preset_is_not_an_aggregated_layout(self, fetch):
        doc = {**BASE_DOC, "presets": {"h200_pd": {
            "hardware": "h200", "strategy": "pd_cluster", "default": True,
            "args": ["--tensor-parallel-size", "8", "--enable-expert-parallel"],
        }}}
        recipe = vllm_recipes.from_json(doc, MODEL_ID)
        assert dict(recipe.layouts) == {}
        assert recipe.expert_parallel is False

    def test_a_role_wider_than_the_node_is_not_used(self, fetch):
        from recommend_instance.render import _disagg_role_layouts
        doc = vllm_recipes.disaggregated_from_json(PD_DOC, MODEL_ID)
        assert _disagg_role_layouts(doc, None, instance_gpus=8)
        assert _disagg_role_layouts(doc, None, instance_gpus=4) == {}

    def test_another_hardwares_rendering_uses_its_hw_path(self, fetch):
        assert vllm_recipes.lookup_disaggregated(MODEL_ID, "B300 288GB", "h200") is None
        assert f"{vllm_recipes.SITE}/{MODEL_ID}/hw/b300/strategies/pd_cluster.json" in fetch
        assert "no pd_cluster" in vllm_recipes.lookup_disaggregated_note(MODEL_ID, "B300 288GB")


class TestDefaultAndExplicitTiers:
    def test_auto_defaults_to_vllm_and_offers_scale_to_zero(self, fetch, new_model):
        code, out, err = new_model(["--instance-type", "p5e.48xlarge"])
        assert code == 0, out + err
        text = " ".join(w for w in out.split() if w != "│")
        assert manifest(out)["kind"] == "VLLMEndpoint"
        assert "scale to zero with llm-d" in text
        assert "--tier llm-d --min-replicas 0" in text

    def test_a_model_with_a_pd_recipe_is_offered_disaggregation(self, fetch, new_model):
        code, out, err = new_model(["--instance-type", "p5e.48xlarge"])
        assert code == 0, out + err
        text = " ".join(w for w in out.split() if w != "│")
        assert "disaggregated (recipe available)" in text
        assert "--tier llm-d-disagg" in text
        tip = text.split("disaggregated (recipe available)", 1)[1].split("Summary:", 1)[0]
        assert "--instance-type p5e.48xlarge" not in tip, "the llm-d tiers do not take an instance type"

    def test_without_a_pd_recipe_there_is_no_disaggregation_tip(self, new_model):
        code, out, err = new_model(["--instance-type", "p5e.48xlarge"])
        assert code == 0, out + err
        assert "scale to zero with llm-d" in out
        assert "disaggregated (recipe available)" not in out
        assert "--tier llm-d-disagg" not in out

    def test_explicit_llm_d_stays_aggregated(self, fetch, new_model):
        code, out, err = new_model(["--tier", "llm-d", "--users", "1000",
                                    "--avg-context", "16384", "--instance-type", "p5e.48xlarge"])
        assert code == 0, out + err
        assert manifest(out)["kind"] == "LLMDEndpoint"

    def test_disaggregation_without_a_recipe_is_refused(self, new_model, monkeypatch):
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda _url: None)
        vllm_recipes.clear_cache()
        code, out, err = new_model(["--tier", "llm-d-disagg", "--instance-type", "p5e.48xlarge"])
        assert code != 0
        assert "no disaggregated recipe" in err
        assert "kind:" not in out


class TestTheManifest:
    TIER = ["--tier", "llm-d-disagg", "--instance-type", "p5e.48xlarge",
            "--users", "100", "--avg-context", "16384"]

    def test_prefill_and_decode_get_the_pd_recipe(self, fetch, new_model):
        code, out, err = new_model(self.TIER)
        assert code == 0, out + err
        spec = manifest(out)["spec"]
        assert (spec["prefillTensorParallelSize"], spec["prefillDataParallelSize"]) == (8, 1)
        assert (spec["decodeTensorParallelSize"], spec["decodeDataParallelSize"]) == (4, 2)
        assert spec["prefillGpuCount"] == 8 and spec["decodeGpuCount"] == 8
        assert spec["prefillExpertParallel"] is True and spec["decodeExpertParallel"] is True
        assert "--compilation-config" not in (spec.get("prefillExtraArgs") or [])
        assert "--compilation-config" in spec["decodeExtraArgs"]
        assert '{"cudagraph_mode":"FULL_DECODE_ONLY"}' in spec["decodeExtraArgs"]
        assert "--trust-remote-code" not in (spec.get("extraArgs") or [])
        assert spec["extraEnv"] == {
            "VLLM_USE_RUST_FRONTEND": "1", "COMMON_FROM_STRATEGY": "1",
            "NCCL_CUMEM_ENABLE": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        }

    def test_the_aggregated_tiers_keep_the_common_recipe(self, fetch, new_model):
        code, out, err = new_model(["--tier", "llm-d", "--instance-type", "p5e.48xlarge"])
        assert code == 0, out + err
        spec = manifest(out)["spec"]
        assert "prefillExtraArgs" not in spec and "decodeExtraArgs" not in spec
        assert spec["extraArgs"] == ["--trust-remote-code"]
        assert "compilation-config" not in out

    def test_a_user_extra_arg_wins_over_the_role_recipe(self, fetch, new_model):
        argv = [*self.TIER, "--extra-arg", '["--compilation-config", "{}"]']
        code, out, err = new_model(argv)
        assert code == 0, out + err
        spec = manifest(out)["spec"]
        assert "--compilation-config" not in (spec.get("decodeExtraArgs") or [])
        assert '"--compilation-config"' not in json.dumps(spec.get("prefillExtraArgs") or [])
        assert spec["extraArgs"] == ["--compilation-config", "{}"]

    def test_json_and_the_pick_use_the_decode_layout(self, fetch, new_model):
        _code, out, _err = new_model([*self.TIER, "--json"])
        doc = json.loads(out)
        assert doc["recommended"]["layout"] == "TP4 × DP2"
        assert doc["recommended"]["max_concurrent_seqs"] == 80