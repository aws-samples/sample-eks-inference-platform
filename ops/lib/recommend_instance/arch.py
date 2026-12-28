"""Architecture facts for sizing, read from a model's config.json.

Two things decide memory and speed beyond the parameter count:

- the KV cache: which layers hold one, how many elements per token each holds,
  and for sliding-window layers how far back. Full attention stores K and V
  for every KV head; MLA (DeepSeek) stores one compressed latent per layer;
  linear-attention and Mamba layers hold a small fixed state instead (left
  out: it does not grow with the context);
- for a mixture of experts, the weights one token reads: everything that is
  not an expert, plus its top-k experts.

Every family names these differently; each rule below names the families it
was written for. A config that matches none of them is treated as plain full
attention over every layer, as before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_FULL = frozenset({"full_attention", "attention", "global_attention"})
_WINDOW = frozenset({"sliding_attention", "local_attention", "sliding_window_attention"})


@dataclass(frozen=True)
class Attention:
    full_layers:     int        # layers whose KV cache grows with the whole context
    window_layers:   int        # layers that keep at most `window` tokens
    window:          int
    elems_per_layer: int        # KV elements per token in one layer
    latent:          bool       # MLA: one latent, the same on every tensor-parallel rank


@dataclass(frozen=True)
class Moe:
    experts:       int          # routed experts per MoE layer (0: dense)
    active:        int          # experts a token is routed to
    expert_params: int          # parameters of all routed experts together
    active_params: int          # parameters one token reads


def _int(cfg: dict, *keys: str, default: int = 0) -> int:
    for k in keys:
        v = cfg.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v:
            return int(v)
    return default


def num_layers(cfg: dict) -> int:
    return _int(cfg, "num_hidden_layers", "n_layer", "num_layers")


# The keys vLLM reads the context window from, in its order (v0.33.0,
# model_arch_config_convertor.derive_max_model_len_and_key).
_WINDOW_KEYS = ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "model_max_length",
                "max_target_positions", "max_sequence_length", "max_seq_length", "seq_len")


# A model_max_length above this is a "no limit" placeholder (transformers
# writes int(1e30)), not a window.
MAX_STATED_WINDOW = 100_000_000


def context_window(cfg: dict) -> int:
    """The model's context window as vLLM derives it: the smallest of the keys
    above, then model_max_length when the config sets it (Command-R, Inkling).
    4096 when none is stated."""
    found = [v for v in (_int(cfg, k) for k in _WINDOW_KEYS) if v]
    stated = _int(cfg, "model_max_length")
    if stated and stated <= MAX_STATED_WINDOW:
        return stated
    return min(found) if found else 4096


def attention(cfg: dict) -> Attention:
    layers = num_layers(cfg)
    heads = _int(cfg, "num_attention_heads", "n_head")
    kv_heads = _int(cfg, "num_key_value_heads", default=heads)
    hidden = _int(cfg, "hidden_size", "n_embd")
    head_dim = _int(cfg, "head_dim", default=hidden // heads if heads else 0)

    rank = _int(cfg, "kv_lora_rank")
    if rank:                                         # MLA: DeepSeek-V2/V3, Kimi-K2
        elems, latent = rank + _int(cfg, "qk_rope_head_dim"), True
    else:
        elems, latent = 2 * kv_heads * head_dim, False

    window = _int(cfg, "sliding_window")
    if window and window >= context_window(cfg):
        window = 0                                   # wider than the context: full attention (Phi-4-mini)
    full, window_layers = layers, 0
    types = cfg.get("layer_types")
    pattern = cfg.get("hybrid_override_pattern")
    if isinstance(types, list) and types:            # gpt-oss, Qwen4, Granite-4, Gemma-3 (newer)
        full = sum(1 for t in types if t in _FULL)
        window_layers = sum(1 for t in types if t in _WINDOW)
    elif isinstance(pattern, str) and pattern:       # Nemotron-H: '*' attention, 'M' Mamba, '-' MLP
        full = pattern.count("*")
    elif _int(cfg, "full_attention_interval"):       # Qwen3-Next (older configs)
        full = layers // _int(cfg, "full_attention_interval")
    elif window and _int(cfg, "sliding_window_pattern"):   # Gemma-3: 1 global layer in every N
        full = layers // _int(cfg, "sliding_window_pattern")
        window_layers = layers - full
    elif window and cfg.get("use_sliding_window", True) is not False:   # Mistral v0.1: every layer
        full, window_layers = 0, layers
    return Attention(full_layers=full, window_layers=window_layers,
                     window=window if window_layers else 0, elems_per_layer=elems, latent=latent)


def kv_bytes(a: Attention, bytes_per_elem: float, tokens: int) -> float:
    """KV cache of one sequence of `tokens` tokens."""
    held = a.full_layers * tokens + a.window_layers * min(tokens, a.window)
    return held * a.elems_per_layer * bytes_per_elem


def moe(cfg: dict, params: int) -> Moe:
    experts = _int(cfg, "num_local_experts", "num_experts", "n_routed_experts")
    active = _int(cfg, "num_experts_per_tok", "experts_per_token", "num_experts_per_token", "moe_k")
    if experts <= 1 or active <= 0 or params <= 0:
        return Moe(0, 0, 0, params)
    # Experts that work at a smaller width than the model's (a latent
    # projection around them: Nemotron 3, NemoChonk) hold latent x inter each.
    hidden = _int(cfg, "moe_latent_size", "hidden_size", "n_embd")
    inter = _int(cfg, "moe_intermediate_size", "intermediate_size")
    pattern = cfg.get("hybrid_override_pattern")
    if isinstance(pattern, str) and "E" in pattern:                        # Nemotron-H/NemoChonk: 'E' MoE
        moe_layers = pattern.count("E")
    else:
        moe_layers = num_layers(cfg) - _int(cfg, "first_k_dense_replace")  # DeepSeek: first k dense
        moe_layers -= len(cfg.get("mlp_only_layers") or ())                 # Qwen-MoE
        step = _int(cfg, "decoder_sparse_step", default=1)
        if step > 1:
            moe_layers //= step
    if not (hidden and inter and moe_layers > 0):
        return Moe(experts, active, 0, 0)            # unknown sizes: the caller's estimate stands
    # Gated experts (SwiGLU) hold three matrices, plain ones (Ergo's ReLU^2) two:
    # three is impossible when it would exceed the whole model.
    matrices = 3 if moe_layers * experts * 3 * hidden * inter <= params else 2
    # Keep at least 2 % for what is not an expert (attention, embeddings,
    # norms, shared experts) where the config's sizes round above the total.
    expert_params = min(moe_layers * experts * matrices * hidden * inter, int(params * 0.98))
    return Moe(experts, active, expert_params, int(params - expert_params * (1 - active / experts)))


_NAMED_ACTIVE = re.compile(r"\d+(?:\.\d+)?[BT]-A(\d+(?:\.\d+)?)B(?:\b|-|$)", re.I)   # 35B-A3B, 1T-A52B


def named_active_params(model_id: str) -> float:
    """Active parameters an MoE's name states ("...-35B-A3B" -> 3e9), else 0."""
    m = _NAMED_ACTIVE.search(model_id.split("/")[-1])
    return float(m.group(1)) * 1e9 if m else 0.0


_NAMED_TOTAL = re.compile(r"(?:^|-)(\d+(?:\.\d+)?)([BT])(?=-|$)", re.I)


def named_total_params(model_id: str) -> float:
    """Total parameters a name states ("...-422B-A24B" -> 422e9, "...-1T-..." ->
    1e12), else 0. For a checkpoint Hugging Face counts no parameters of."""
    m = _NAMED_TOTAL.search(model_id.split("/")[-1])
    if not m:
        return 0.0
    return float(m.group(1)) * (1e12 if m.group(2).upper() == "T" else 1e9)


def reconcile_active(computed: float, named: float) -> float:
    """The active parameters to size with: the config's figure, unless the name
    states one and the config's is more than 1.5x that (parts of the checkpoint
    the config does not describe, counted as read by every token)."""
    if named and computed > 1.5 * named:
        return named
    return computed
