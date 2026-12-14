"""new-model sizes any model the same way, not only the ones it was calibrated on.

Found in a review against 24 Hugging Face models of different families and
the 584 recipes on recipes.vllm.ai (2026-12-08):

- a Mistral repo holds its weights twice (consolidated*.safetensors and
  Hugging Face shards): a pre-quantized one was sized at twice its weight
  (mistralai/Devstral-2-123B-Instruct-2512, FP8: 239 GiB for 119);
- an NVIDIA ModelOpt checkpoint names its quantization in hf_quant_config.json,
  not config.json: nvidia/Llama-3.3-70B-Instruct-FP8 was sized as bf16 (131 GiB
  for 68), and an NVFP4 one was refused;
- a config that writes null for a field (head_dim, num_key_value_heads)
  stopped new-model with a traceback;
- one unusable optional feature (a speculative config with a placeholder path,
  or no method) threw the whole recipe away, parsers included: 20 recipes,
  Qwen/Qwen3-Coder-30B-A3B-Instruct among them, which then got the hermes
  tool-call parser instead of its recipe's qwen3_coder;
- a recipe's opt-in presets (benchmark lanes) were taken as its layout, and a
  preset for one checkpoint variant applied to the others;
- the context one request gets ignored the KV cache vLLM copies on every
  tensor-parallel rank (KV heads fewer than TP, an MLA latent).
"""
from __future__ import annotations

import copy

import pytest

from recommend_instance import arch, context, model as mod, vllm_recipes
from recommend_instance.model import ModelSpec

GIB = 1024 ** 3


def _hf(files: dict[str, object]):
    """A fake Hugging Face: url suffix -> JSON (an exception instance raises)."""
    def get(url, token):
        for suffix, value in files.items():
            if url.endswith(suffix):
                if isinstance(value, Exception):
                    raise value
                return copy.deepcopy(value)
        raise OSError(f"404 {url}")
    return get


LLAMA = {"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 32, "hidden_size": 4096,
         "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128256,
         "max_position_embeddings": 131072, "intermediate_size": 14336}


class TestCheckpointSize:
    def test_a_mistral_repo_counts_its_weights_once(self, monkeypatch):
        siblings = [{"rfilename": "consolidated.safetensors", "size": 120 * GIB}] + \
                   [{"rfilename": f"model-{i:05d}-of-00002.safetensors", "size": 60 * GIB} for i in (1, 2)]
        monkeypatch.setattr(mod, "_http_get_json", _hf({"?blobs=true": {"siblings": siblings}}))
        assert mod._checkpoint_bytes("mistralai/Devstral", None) == 120 * GIB

    def test_a_consolidated_file_alone_is_the_checkpoint(self, monkeypatch):
        siblings = [{"rfilename": "consolidated.safetensors", "size": 45 * GIB}]
        monkeypatch.setattr(mod, "_http_get_json", _hf({"?blobs=true": {"siblings": siblings}}))
        assert mod._checkpoint_bytes("mistralai/Small", None) == 45 * GIB


class TestModelOpt:
    def _fetch(self, monkeypatch, cfg, quant=None):
        siblings = [{"rfilename": "model-00001-of-00002.safetensors", "size": 40 * GIB},
                    {"rfilename": "model-00002-of-00002.safetensors", "size": 28 * GIB}]
        if quant:
            siblings.append({"rfilename": "hf_quant_config.json", "size": 300})
        files = {"/config.json": cfg, "hf_quant_config.json": {"quantization": quant} if quant else OSError(),
                 "?blobs=true": {"siblings": siblings},
                 "/api/models/nvidia/model": {"siblings": siblings,
                                              "safetensors": {"parameters": {"BF16": int(2e9), "F8_E4M3": int(68e9)}}}}
        monkeypatch.setattr(mod, "_http_get_json", _hf(files))
        return mod.fetch_model("nvidia/model", None)

    def test_fp8_from_hf_quant_config_is_sized_from_its_files(self, monkeypatch):
        m = self._fetch(monkeypatch, LLAMA, {"quant_algo": "FP8", "kv_cache_quant_algo": "FP8"})
        assert (m.checkpoint_quant, m.checkpoint_quant_method, m.checkpoint_bytes) == ("fp8", "modelopt", 68 * GIB)

    def test_without_hf_quant_config_it_is_unquantized(self, monkeypatch):
        m = self._fetch(monkeypatch, LLAMA)
        assert (m.checkpoint_quant, m.checkpoint_quant_method) == ("", "")

    @pytest.mark.parametrize("qc, label", [
        ({"quant_method": "modelopt", "quant_algo": "NVFP4"}, "int4"),
        ({"quant_method": "modelopt", "quant_algo": "FP8"}, "fp8"),
        ({"quant_method": "modelopt", "quant_algo": "W4A8_AWQ"}, "int4"),
        # ModelOpt NVFP4 written in the compressed-tensors layout (nvidia/*-NVFP4)
        ({"quant_method": "modelopt",
          "config_groups": {"g": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}}, "int4"),
    ])
    def test_its_formats_map_to_a_size_class(self, qc, label):
        assert mod.checkpoint_quant_from_config({"quantization_config": qc}) == (label, "modelopt")


def test_null_fields_in_a_config_mean_not_stated(monkeypatch):
    cfg = {**LLAMA, "head_dim": None, "num_key_value_heads": None, "intermediate_size": None, "vocab_size": None}
    files = {"/config.json": cfg, "/api/models/org/m": {"safetensors": {"parameters": {"BF16": int(8e9)}}}}
    monkeypatch.setattr(mod, "_http_get_json", _hf(files))
    m = mod.fetch_model("org/m", None)
    assert (m.head_dim, m.num_kv_heads, m.vocab_size) == (128, 32, 32000)


# --------------------------------------------------------------------------- #
# Recipes                                                                     #
# --------------------------------------------------------------------------- #

def _doc(**extra) -> dict:
    doc = {"hf_id": "org/m", "meta": {"hardware": {"h100": "verified"}},
           "recommended_command": {"hardware": "h100", "strategy": "single_node_tp"},
           "model": {"model_id": "org/m", "base_args": [], "base_env": {}},
           "features": {"tool_calling": {"args": ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"]}},
           "opt_in_features": [], "variants": {"default": {}}, "hardware_overrides": {}, "presets": {}}
    doc.update(extra)
    return doc


class TestAnUnusableFeatureKeepsTheRecipe:
    @pytest.mark.parametrize("config", [
        '{"method": "eagle3", "model": "your_eagle3_model_path", "num_speculative_tokens": 3}',
        '{"method": "dflash", "model": "$DFLASH_DIR", "num_speculative_tokens": 7}',
        '{"num_speculative_tokens": 4}',
    ])
    def test_the_parsers_stay_and_the_draft_goes(self, config):
        doc = _doc()
        doc["features"]["spec_decoding"] = {"args": ["--speculative-config", config]}
        doc["opt_in_features"] = ["spec_decoding"]
        r = vllm_recipes.from_json(doc, "org/m")
        assert r.tool_call_parser == "qwen3_coder"
        assert r.speculative == ()
        assert any("speculative decoding is not used" in n for n in r.notes)

    def test_a_draft_named_without_a_method_is_kept(self):
        # vLLM infers the method from the draft (the Gemma 4 recipes).
        doc = _doc()
        flags = ["--speculative-config", '{"model":"google/gemma-4-12B-it-assistant","num_speculative_tokens":4}']
        doc["features"]["spec_decoding"] = {"args": flags}
        assert vllm_recipes.from_json(doc, "org/m").speculative == tuple(flags)

    def test_other_opt_in_features_stay_off(self):
        doc = _doc(opt_in_features=["long_context"])
        doc["features"]["long_context"] = {"args": ["--hf-overrides", "{}"]}
        assert "--hf-overrides" not in vllm_recipes.from_json(doc, "org/m").extra_args


class TestPresetLayouts:
    def test_an_opt_in_preset_is_not_the_layout(self):
        doc = _doc(presets={"bench": {"hardware": "h100", "strategy": "single_node_tp",
                                      "args": ["--tensor-parallel-size", "2"]}})
        assert vllm_recipes.from_json(doc, "org/m").layouts == {}

    def test_the_default_preset_is_with_its_tp_field(self):
        doc = _doc(presets={"lane": {"hardware": "h100", "strategy": "single_node_tp", "default": True, "tp": 4,
                                     "args": ["--max-num-seqs", "64"]}})
        lay = vllm_recipes.from_json(doc, "org/m").layouts["H100 80GB"]
        assert (lay.tp, lay.dp, lay.extra_args) == (4, 1, ("--max-num-seqs", "64"))

    def test_a_preset_for_another_variant_does_not_apply(self):
        doc = _doc(presets={"fp8": {"hardware": "h100", "strategy": "single_node_tp", "default": True,
                                    "variants": ["fp8"], "args": ["--tensor-parallel-size", "2"]}},
                   variants={"default": {}, "fp8": {"model_id": "org/m-FP8"}})
        assert vllm_recipes.from_json(doc, "org/m").layouts == {}
        assert vllm_recipes.from_json(doc, "org/m-FP8").layouts["H100 80GB"].tp == 2


# --------------------------------------------------------------------------- #
# The context a request gets                                                  #
# --------------------------------------------------------------------------- #

def _spec(kv_heads: int, cfg_extra: dict | None = None) -> ModelSpec:
    cfg = {**LLAMA, "num_key_value_heads": kv_heads, **(cfg_extra or {})}
    return ModelSpec(model_id="org/m", params=int(8e9), num_layers=32, hidden_size=4096, num_heads=32,
                     num_kv_heads=kv_heads, head_dim=128, vocab_size=128256, max_position=10**7,
                     attn=arch.attention(cfg))


@pytest.mark.parametrize("kv_heads, tp, copies", [(8, 8, 1), (4, 8, 2), (1, 8, 8), (8, 1, 1)])
def test_kv_heads_fewer_than_tp_are_copied(kv_heads, tp, copies):
    m = _spec(kv_heads)
    assert context.kv_replication(m, tp) == copies
    one = context.kv_capacity_tokens(m, "fp16", 8 * 80, weights_gb=16, tp=1)
    assert context.kv_capacity_tokens(m, "fp16", 8 * 80, weights_gb=16, tp=tp) == pytest.approx(one / copies, rel=1e-6)


def test_an_mla_latent_sits_on_every_rank():
    m = _spec(32, {"kv_lora_rank": 512, "qk_rope_head_dim": 64})
    assert context.kv_replication(m, 8) == 8


def test_other_accelerators_environment_is_left_out():
    # Qwen/Qwen3-Coder-30B-A3B-Instruct's base_env is its Ascend NPU variant's.
    doc = _doc()
    doc["model"]["base_env"] = {"HCCL_BUFFSIZE": "1024", "PYTORCH_NPU_ALLOC_CONF": "x", "TASK_QUEUE_ENABLE": "1",
                                "VLLM_ROCM_USE_AITER": "1", "OMP_NUM_THREADS": "1", "VLLM_USE_V2": "1"}
    assert dict(vllm_recipes.from_json(doc, "org/m").extra_env) == {"OMP_NUM_THREADS": "1", "VLLM_USE_V2": "1"}


class TestSlidingWindows:
    """microsoft/Phi-4-mini-instruct: sliding_window 262144, wider than its
    131,072-token context. Taken as a window on every layer, a node that does
    not hold 262,144 tokens was said to hold 0 ("Context up to ~0 tokens")."""

    def test_a_window_wider_than_the_context_is_full_attention(self):
        a = arch.attention({**LLAMA, "sliding_window": 262144, "max_position_embeddings": 131072})
        assert (a.full_layers, a.window_layers, a.window) == (32, 0, 0)

    def test_windows_that_do_not_fill_hold_what_fits(self):
        cfg = {**LLAMA, "sliding_window": 4_000_000, "max_position_embeddings": 10_000_000}
        m = ModelSpec(model_id="org/m", params=int(8e9), num_layers=32, hidden_size=4096, num_heads=32,
                      num_kv_heads=8, head_dim=128, vocab_size=128256, max_position=10_000_000,
                      attn=arch.attention(cfg))
        held = context.kv_capacity_tokens(m, "fp16", 24, weights_gb=8)
        assert 0 < held < 4_000_000


class TestTheNodeGivesThePodItsCores:
    """Deployed on ai-platform-bench, 2026-12-08: new-model picked g6.xlarge
    for Qwen2.5-3B, but a VLLMEndpoint's pod requests 4 cores (workerCpu's
    default) and a 4-vCPU node has 3.9 allocatable: Karpenter launched an
    8-vCPU g7.2xlarge. A type that cannot give the pod its kind's cores is not
    an option."""

    def _picks(self, **kw):
        from recommend_instance import catalog, recommend
        m = ModelSpec(model_id="org/m", params=int(3e9), num_layers=36, hidden_size=2048, num_heads=16,
                      num_kv_heads=2, head_dim=128, vocab_size=151936, max_position=32768)
        opts = recommend.find_options(total_need_gb=8.0, num_heads=16, tp_pin=None, require_in_cluster=True,
                                      safety_margin=0.10, prices={i.name: i.price_usd_h for i in catalog.INSTANCES},
                                      max_price=1e9, model=m, **kw)
        return {o.instance.name for o in opts}, opts[0].instance

    def test_a_vllm_endpoint_needs_more_than_4_vcpus(self):
        names, pick = self._picks()
        assert pick.vcpu >= 8 and not {"g6.xlarge", "g5.xlarge", "g6e.xlarge"} & names

    def test_the_llm_d_tier_needs_more_still(self):
        from recommend_instance.cpu import KIND_DEFAULT_CPU, pod_cpu_cap
        _names, pick = self._picks(pod_cpu=KIND_DEFAULT_CPU["LLMDEndpoint"])
        assert pod_cpu_cap(pick.vcpu) >= 8 and pick.vcpu >= 16
