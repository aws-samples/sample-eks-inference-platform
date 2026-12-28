"""new-model reads the context window the way vLLM does.

vLLM v0.33.0 (transformers_utils/model_arch_config_convertor.py,
derive_max_model_len_and_key) takes the smallest of max_position_embeddings,
n_positions, max_seq_len, seq_length, model_max_length, max_target_positions,
max_sequence_length, max_seq_length and seq_len, and then model_max_length
when the config sets it. new-model read three of these keys: Inkling-2-Mini
(only text_config.model_max_length, 1,048,576) came out at 4,096 tokens, and
its KV cache was sized for that (the trending-models check, 2026-12-19).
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


def test_model_max_length_alone():
    assert arch.context_window(cfg("thinkingmachines_Inkling-2-Mini")) == 1_048_576


def test_model_max_length_decides_over_max_position_embeddings():
    """Nemotron-3.5-Decision: max_position_embeddings 262,144, model_max_length 131,073 (its card: 128K)."""
    assert arch.context_window(cfg("nvidia_NVIDIA-Nemotron-3.5-Decision-8B-NVFP4")) == 131_073


@pytest.mark.parametrize("c,window", [
    ({"max_position_embeddings": 32768, "seq_length": 8192}, 8192),     # the smallest
    ({"n_positions": 1024}, 1024),
    ({"max_seq_len": 65536}, 65536),
    ({"max_length": 20, "max_position_embeddings": 4096}, 4096),        # max_length is a generation setting
    ({}, 4096),                                                         # nothing stated
])
def test_the_keys_vllm_reads(c, window):
    assert arch.context_window(c) == window


def test_a_no_limit_placeholder_is_not_a_window():
    """transformers writes int(1e30) for "no limit" (review, 2026-12-19)."""
    from recommend_instance import arch
    cfg = {"max_position_embeddings": 32768, "model_max_length": 1000000000000000019884624838656}
    assert arch.context_window(cfg) == 32768
