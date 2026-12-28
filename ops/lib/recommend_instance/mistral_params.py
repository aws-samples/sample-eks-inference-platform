"""Checkpoints in Mistral's own format: params.json instead of config.json.

Mistral publishes many models only as params.json + consolidated-*.safetensors
+ tekken.json (Mistral-Large-3, the NemoChonk previews). vLLM serves them with
--config-format mistral --tokenizer-mode mistral --load-format mistral: its
adapter (vllm/transformers_utils/configs/mistral.py) turns params.json into a
transformers config. to_config does the same for the keys the sizing reads,
under the names arch.py knows from config.json.
"""

from __future__ import annotations

from typing import Any

# The vLLM flags that read a checkpoint in this format.
SERVE_FLAGS = ("--config-format", "mistral", "--tokenizer-mode", "mistral", "--load-format", "mistral")
# A Mistral 5 hybrid (NemoChonk) has no vLLM architecture name: Mistral's fork
# serves it (the model card, 2026-12-17).
HYBRID_ARCH = "NemoChonkForCausalLM"
HYBRID_FORK = "github.com/mistral/Mistral5-NemoChonk-Preview"
NO_IMAGE = (f"no published vLLM image serves it yet: its model card installs vLLM from Mistral's fork "
            f"({HYBRID_FORK})")

# params.json key -> config.json key.
_TOP = {
    "dim": "hidden_size", "n_layers": "num_hidden_layers", "n_heads": "num_attention_heads",
    "n_kv_heads": "num_key_value_heads", "head_dim": "head_dim", "hidden_dim": "intermediate_size",
    "vocab_size": "vocab_size", "max_position_embeddings": "max_position_embeddings",
    "kv_lora_rank": "kv_lora_rank", "q_lora_rank": "q_lora_rank", "qk_rope_head_dim": "qk_rope_head_dim",
    "qk_nope_head_dim": "qk_nope_head_dim", "v_head_dim": "v_head_dim",
    "quantization_config": "quantization_config",
    # Mistral 5 (NemoChonk): '*' attention, 'M' linear attention, 'E' MoE, '-' MLP.
    "hybrid_layer_pattern": "hybrid_override_pattern",
}
_MOE = {
    "num_experts": "n_routed_experts", "num_experts_per_tok": "num_experts_per_tok",
    "expert_hidden_dim": "moe_intermediate_size", "first_k_dense_replace": "first_k_dense_replace",
    "num_shared_experts": "n_shared_experts",
    # NemoChonk's experts work at a smaller width than the model's.
    "expert_latent_dim": "moe_latent_size",
}


def is_hybrid(p: dict[str, Any]) -> bool:
    """A Mistral 5 hybrid (NemoChonk): linear-attention and attention layers in
    a pattern. No vLLM release reads it (Mistral's own vLLM fork does)."""
    return bool(p.get("hybrid_layer_pattern"))


def architecture(p: dict[str, Any]) -> str:
    """The text model's architecture vLLM maps params.json to (its adapter, main
    on 2026-12-18). A model with a vision encoder is wrapped in
    PixtralForConditionalGeneration around this one: this decides whether a vLLM
    release can load it."""
    if is_hybrid(p):
        return HYBRID_ARCH
    moe = p.get("moe") or {}
    if p.get("dsa"):
        return "MistralLarge4ForCausalLM"
    if moe and (moe.get("num_shared_experts") or 0) > 0:
        return "MistralLarge3ForCausalLM"
    return "MixtralForCausalLM" if moe else "MistralForCausalLM"


def _present(src: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    return {dst: src[key] for key, dst in names.items() if src.get(key) is not None}


def to_config(p: dict[str, Any]) -> dict[str, Any]:
    """params.json as the config.json keys the sizing reads (arch.py, fetch_model)."""
    moe = p.get("moe") if isinstance(p.get("moe"), dict) else {}
    return {"architectures": [architecture(p)], **_present(p, _TOP), **_present(moe, _MOE)}


def size_class(p: dict[str, Any], checkpoint_bytes: int, params: int) -> str:
    """The WEIGHT_BYTES label a checkpoint is sized at when its quantization_config
    names none (NemoChonk has none; Large 4's modelopt MIXED_PRECISION mixes
    FP8 and NVFP4): from its bits per parameter. "" when unquantized or unknown."""
    if checkpoint_bytes <= 0 or params <= 0:
        return ""
    bits = checkpoint_bytes * 8 / params
    if bits <= 6:
        mxfp4 = (p.get("converted") or {}).get("PackMxfp4RoutedExperts") or \
            (p.get("moe") or {}).get("experts_fake_quant") == "mxfp4"
        return "mxfp4" if mxfp4 else "int4"
    return "fp8" if bits <= 12 else ""


def serve_flags(taken: set[str], streaming: bool) -> list[str]:
    """The flags that make vLLM read the format, without those already given
    (`taken`: the user's, the recipe's). Streamed weights: the platform sets
    --load-format runai_streamer, which reads the consolidated files too."""
    taken = {f.replace("_", "-") for f in taken}             # vLLM reads --load_format as --load-format
    pairs = zip(SERVE_FLAGS[::2], SERVE_FLAGS[1::2])
    return [t for flag, value in pairs
            if flag not in taken and not (streaming and flag == "--load-format") for t in (flag, value)]
