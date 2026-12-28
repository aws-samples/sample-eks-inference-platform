"""new-model sizes checkpoints in Mistral's own format (params.json).

Mistral publishes many models only as params.json + consolidated-*.safetensors
+ tekken.json, with no config.json (Mistral-Large-3 a year after release, the
NemoChonk previews of 2026-12-17). vLLM serves them with --config-format
mistral; new-model stopped with "has no config.json".

The fixtures are the models' params.json as Hugging Face served them on
2026-12-18 (quantization_config's per-layer lists and ignore lists dropped:
not read). The checkpoint sizes are the repos' consolidated-*.safetensors.
The model cards state the hardware: NemoChonk-Flash 8 x H100, 4 x H200,
2 x B200 or 2 x B300; NemoChonk-Nano one H100 or H200.
"""
from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

from recommend_instance import arch, mistral_params, model as mod

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "mistral_params"
GB = 1e9

FLASH = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
NANO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
LARGE3 = "mistralai/Mistral-Large-3-675B-Instruct-2512"
SMALL4 = "mistralai/Mistral-Small-4-119B-2603-NVFP4"
LARGE4 = "mistralai/Mistral-Large-4-1T-A52B-NVFP4"
CHECKPOINT_BYTES = {FLASH: 258_333_087_701, NANO: 63_357_639_373, LARGE3: 681_538_639_639,
                    SMALL4: 70_841_381_142, LARGE4: 610_096_072_460}


def params(model_id: str) -> dict:
    return json.loads((FIXTURES / f"{model_id.replace('/', '_')}.json").read_text(encoding="utf-8"))


def cfg(model_id: str) -> dict:
    return mistral_params.to_config(params(model_id))


class TestTranslation:
    def test_the_basic_shape_is_named_as_in_config_json(self):
        c = cfg(FLASH)
        assert (c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"],
                c["head_dim"], c["vocab_size"], c["max_position_embeddings"]) == (
            5632, 92, 32, 1, 256, 262144, 1048576)

    def test_the_vision_encoder_is_not_taken_for_the_language_model(self):
        c = cfg(FLASH)
        assert "vision_encoder" not in c and c["hidden_size"] == 5632

    @pytest.mark.parametrize("model_id,arch_name", [
        (LARGE3, "MistralLarge3ForCausalLM"),       # MoE with a shared expert (vLLM's own mapping)
        (SMALL4, "MistralLarge3ForCausalLM"),
        (LARGE4, "MistralLarge4ForCausalLM"),       # sparse attention (dsa)
    ])
    def test_the_architecture_is_the_one_vllm_maps_params_json_to(self, model_id, arch_name):
        assert cfg(model_id)["architectures"] == [arch_name]

    def test_a_mistral_5_hybrid_is_named_for_what_it_is(self):
        assert mistral_params.is_hybrid(params(FLASH)) and mistral_params.is_hybrid(params(NANO))
        assert not mistral_params.is_hybrid(params(LARGE4))


class TestArchitecture:
    @pytest.mark.parametrize("model_id,full", [(FLASH, 12), (NANO, 8), (LARGE3, 61), (LARGE4, 72)])
    def test_only_attention_layers_hold_a_kv_cache(self, model_id, full):
        """NemoChonk: '*' attention, 'M' linear attention (a fixed state), 'E' MoE, '-' MLP."""
        assert arch.attention(cfg(model_id)).full_layers == full

    def test_one_kv_head_stores_one_k_and_v(self):
        assert arch.attention(cfg(FLASH)).elems_per_layer == 2 * 1 * 256

    @pytest.mark.parametrize("model_id,rank", [(LARGE3, 512), (SMALL4, 256), (LARGE4, 512)])
    def test_mla_stores_one_latent(self, model_id, rank):
        a = arch.attention(cfg(model_id))
        assert a.latent and a.elems_per_layer == rank + 64

    @pytest.mark.parametrize("model_id,total,active", [
        (FLASH, 422e9, 24e9),        # 36 'E' layers x 512 experts x 2 x 1536 latent x 7168
        (NANO, 95e9, 7e9),           # 28 'E' layers x 512 x 2 x 768 x 4096
    ])
    def test_experts_work_at_the_latent_width(self, model_id, total, active):
        m = arch.moe(cfg(model_id), int(total))
        assert (m.experts, m.active) == (512, 10)
        assert 0.85 * total < m.expert_params < total
        assert active * 0.8 < m.active_params < active * 1.2

    def test_deepseek_style_moe_skips_its_dense_layers(self):
        m = arch.moe(cfg(LARGE3), int(675e9))
        assert (m.experts, m.active) == (128, 4)
        assert m.expert_params == 58 * 128 * 3 * 7168 * 4096


def _repo(monkeypatch, model_id: str):
    """Hugging Face as it answers for a Mistral-format repo: no config.json."""
    files = ["params.json", "tekken.json", "consolidated.safetensors.index.json", "README.md",
             "consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors"]
    total = CHECKPOINT_BYTES[model_id]
    sizes = {files[4]: total // 2, files[5]: total - total // 2}

    def get(url, token):
        if url.endswith("/params.json"):
            return params(model_id)
        if url.endswith(".json") and "/resolve/" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
        return {"siblings": [{"rfilename": f, "size": sizes.get(f, 1000)}
                             for f in files], "safetensors": None}
    monkeypatch.setattr(mod, "_http_get_json", get)


class TestFetchModel:
    @pytest.mark.parametrize("model_id,total,quant", [
        (FLASH, 422e9, "mxfp4"),     # MXFP4 experts (converted: PackMxfp4RoutedExperts), 4.9 bits/parameter
        (NANO, 95e9, "mxfp4"),
        (LARGE3, 675e9, "fp8"),      # compressed-tensors FP8_BLOCK
        (SMALL4, 119e9, "int4"),     # compressed-tensors NVFP4
        (LARGE4, 1e12, "int4"),      # modelopt MIXED_PRECISION: from its size, 4.9 bits/parameter
    ])
    def test_a_mistral_format_checkpoint_is_sized_as_stored(self, monkeypatch, model_id, total, quant):
        _repo(monkeypatch, model_id)
        m = mod.fetch_model(model_id, None)
        assert m.checkpoint_format == "mistral"
        assert m.params == pytest.approx(total, rel=0.01)       # the name's size: Hugging Face counts none
        assert m.checkpoint_quant == quant and m.checkpoint_quant_method
        assert m.checkpoint_bytes == CHECKPOINT_BYTES[model_id]

    def test_flash_reads_its_active_weights_and_its_kv_layers(self, monkeypatch):
        _repo(monkeypatch, FLASH)
        m = mod.fetch_model(FLASH, None)
        assert m.is_moe and (m.num_experts, m.active_experts) == (512, 10)
        assert m.active_params == pytest.approx(24e9, rel=0.2)
        assert m.attn.full_layers == 12 and m.num_kv_heads == 1

    def test_a_config_json_checkpoint_is_not_mistral_format(self, monkeypatch):
        def get(url, token):
            if url.endswith("/config.json"):
                return {"architectures": ["LlamaForCausalLM"], "hidden_size": 4096, "num_hidden_layers": 32,
                        "num_attention_heads": 32, "num_key_value_heads": 8}
            return {"siblings": [], "safetensors": {"total": 8_000_000_000}}
        monkeypatch.setattr(mod, "_http_get_json", get)
        assert mod.fetch_model("org/llama", None).checkpoint_format == ""


class TestNamedSize:
    @pytest.mark.parametrize("model_id,total", [
        (FLASH, 422e9), (LARGE3, 675e9), (SMALL4, 119e9), (LARGE4, 1e12),
        ("org/model-7B", 7e9), ("org/model", 0.0), ("org/Qwen4-35B-A3B", 35e9),
    ])
    def test_total_parameters_from_the_name(self, model_id, total):
        assert arch.named_total_params(model_id) == total


@pytest.mark.parametrize("model_id,active", [(LARGE4, 52e9), ("org/Qwen4-35B-A3B", 3e9), (FLASH, 24e9)])
def test_active_parameters_from_the_name_with_a_trillion_total(model_id, active):
    assert arch.named_active_params(model_id) == active


def test_large_4_is_sized_with_its_named_active_weights(monkeypatch):
    _repo(monkeypatch, LARGE4)
    assert mod.fetch_model(LARGE4, None).active_params == pytest.approx(52e9, rel=0.01)


def test_no_precision_is_guessed_from_an_estimated_parameter_count(monkeypatch):
    """A name without a size: the bytes per parameter would rest on a rough estimate."""
    _repo(monkeypatch, FLASH)
    m = mod.fetch_model("mistralai/NemoChonk-Flash-Preview", None)
    assert m.checkpoint_quant == "" and any("--quant" in w for w in m.warnings)
