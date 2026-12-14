"""Architecture facts the sizing needs, read from a model's config.json.

Found in the recommender review (2026-12-05): every layer was sized as full
attention with K and V over all KV heads, and an MoE model's active weights
were a fixed 15 % + experts share. For the families below that was 2-25x off:

- MLA (DeepSeek): one latent of kv_lora_rank + qk_rope_head_dim per layer;
- hybrid models: only the attention layers hold a KV cache (Qwen4/Qwen3-Next
  linear attention, Granite-4 and Nemotron-H Mamba);
- sliding window (gpt-oss): those layers hold at most the window;
- MoE: DeepSeek names its experts n_routed_experts; the active weights follow
  from the expert size in the config.

The fixtures are the models' config.json as Hugging Face served them on
2026-12-05.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from recommend_instance import arch

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf_configs"


def cfg(name: str) -> dict:
    c = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    t = c.get("text_config")
    return {**c, **t} if isinstance(t, dict) else c


class TestAttentionLayout:
    @pytest.mark.parametrize("name,full,window_layers,window", [
        ("mistralai_Mistral-7B-Instruct-v0.3", 32, 0, 0),       # plain full attention
        ("openai_gpt-oss-120b", 18, 18, 128),                   # layer_types: half sliding (128)
        ("Qwen_Qwen4-35B-A3B", 10, 0, 0),                       # 30 linear-attention layers
        ("Qwen_Qwen3-Next-80B-A3B-Instruct", 12, 0, 0),         # full_attention_interval 4
        ("ibm-granite_granite-4.0-tiny-preview", 4, 0, 0),      # 36 Mamba layers
        ("nvidia_NVIDIA-Nemotron-Nano-9B-v2", 4, 0, 0),         # hybrid_override_pattern: 4 '*'
        ("deepseek-ai_DeepSeek-V3", 61, 0, 0),
    ])
    def test_layers_that_hold_a_kv_cache(self, name, full, window_layers, window):
        a = arch.attention(cfg(name))
        assert (a.full_layers, a.window_layers, a.window) == (full, window_layers, window)

    def test_mla_stores_one_latent_per_layer(self):
        a = arch.attention(cfg("deepseek-ai_DeepSeek-V3"))
        assert a.elems_per_layer == 512 + 64                    # kv_lora_rank + qk_rope_head_dim

    def test_gqa_stores_k_and_v_per_kv_head(self):
        a = arch.attention(cfg("mistralai_Mistral-7B-Instruct-v0.3"))
        assert a.elems_per_layer == 2 * 8 * 128                 # K+V x 8 KV heads x head_dim 128
        assert a.latent is False

    def test_kv_bytes_count_the_window_once_it_is_full(self):
        a = arch.attention(cfg("openai_gpt-oss-120b"))
        per_layer = 2 * 8 * 64 * 2                              # fp16
        assert arch.kv_bytes(a, 2, tokens=100) == 36 * per_layer * 100
        assert arch.kv_bytes(a, 2, tokens=10_000) == (18 * 10_000 + 18 * 128) * per_layer


class TestMoe:
    def test_deepseek_names_its_experts_differently(self):
        m = arch.moe(cfg("deepseek-ai_DeepSeek-V3"), params=671_000_000_000)
        assert (m.experts, m.active) == (256, 8)
        # 58 MoE layers (first_k_dense_replace 3) x 256 x 3 x 7168 x 2048
        assert m.expert_params == pytest.approx(58 * 256 * 3 * 7168 * 2048, rel=0.01)
        assert 30e9 < m.active_params < 45e9                    # DeepSeek states 37B active

    def test_gpt_oss_active_share_from_its_expert_size(self):
        m = arch.moe(cfg("openai_gpt-oss-120b"), params=116_800_000_000)
        assert 4e9 < m.active_params < 6.5e9                    # OpenAI states 5.1B active

    def test_qwen3_30b_a3b(self):
        m = arch.moe(cfg("Qwen_Qwen3-30B-A3B"), params=30_500_000_000)
        assert 2.5e9 < m.active_params < 4e9                    # 3.3B active

    def test_ergo_experts_are_not_gated(self):
        # 64 x 256 x 3 x 8192 x 4096 would exceed the model: Ergo's ReLU^2
        # experts have two matrices.
        m = arch.moe(cfg("Amazon-FMR_Ergo"), params=1_105_550_933_760)
        assert m.expert_params < 1_105_550_933_760
        assert 35e9 < m.active_params < 60e9

    def test_mixtral(self):
        m = arch.moe(cfg("mistralai_Mixtral-8x7B-Instruct-v0.1"), params=46_700_000_000)
        assert 11e9 < m.active_params < 14e9                    # 12.9B active

    def test_dense_model(self):
        m = arch.moe(cfg("mistralai_Mistral-7B-Instruct-v0.3"), params=7_250_000_000)
        assert m.experts == 0 and m.active_params == 7_250_000_000 and m.expert_params == 0


def test_gpt2_window_is_n_positions():
    assert arch.context_window(cfg("openai-community_gpt2")) == 1024
    assert arch.context_window(cfg("mistralai_Mistral-7B-Instruct-v0.3")) == 32768


class TestNamedActiveParams:
    """An MoE's name often states its active parameters (Qwen3-30B-A3B, Qwen4-35B-A3B,
    Qwen3-235B-A22B). Qwen/Qwen4-35B-A3B's checkpoint holds 56.8B parameters, of which
    the config's experts, vision tower and MTP layer explain ~35B: the rest would be read
    as if every token used it (25.6B "active"). When the config's figure is far above the
    name's, the name wins."""

    @pytest.mark.parametrize("mid,expected", [("Qwen/Qwen4-35B-A3B", 3e9), ("Qwen/Qwen3-235B-A22B-Instruct-2507", 22e9),
                                              ("org/Model-80B-A3.5B", 3.5e9), ("org/plain-7B", 0), ("org/A3B-thing", 0)])
    def test_the_name(self, mid, expected):
        assert arch.named_active_params(mid) == expected

    def test_far_above_the_name_the_name_wins(self):
        assert arch.reconcile_active(computed=25.6e9, named=3e9) == 3e9

    def test_close_to_the_name_the_config_stays(self):
        assert arch.reconcile_active(computed=3.3e9, named=3e9) == 3.3e9
        assert arch.reconcile_active(computed=5.7e9, named=0) == 5.7e9
