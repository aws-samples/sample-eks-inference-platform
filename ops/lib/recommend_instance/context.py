"""The context length a model is served with (maxModelLen), and what it gets.

By default a manifest says maxModelLen: -1 (AUTO_MAX_MODEL_LEN). vLLM (v0.33:
vllm/v1/core/kv_cache_planning.py, _auto_fit_max_model_len) then starts with
the model's full window when the KV cache holds it, otherwise with the most it
holds, and logs which ("Auto-fit max_model_len: reduced from N to M"). The
instance is still chosen for a sequence of SIZING_SEQ tokens (or the model's
window, when shorter): the context a model gets is what its node holds.

An explicit --seq N pins N. vLLM refuses a value above the model's window
("User-specified max_model_len ... is greater than the derived
max_model_len") unless the config extends the window by RoPE scaling, so
new-model refuses it first in the plain case.
"""

from __future__ import annotations

from .catalog import KV_BYTES

AUTO_MAX_MODEL_LEN = -1
SIZING_SEQ = 8192
MIN_SEQ = 256                       # a prompt and an answer; vLLM refuses 0 and negatives
GPU_MEMORY_UTILIZATION = 0.9        # what the serving kinds pass to vLLM
# vLLM's own memory on each GPU beside the weights and the KV cache: CUDA
# context, activations, CUDA graphs. Measured (benchmarks, us-west-2,
# 2026-12-05/06, without speculative decoding): 4.5 GiB (Qwen3-30B-A3B and
# gpt-oss-120b on H100), 5.0 (Llama-3.3-70B, TP8 H100), 5.1 (Ergo, B300).
# Until 2026-12-19 15 % of the weights: Matilda-Quokka-40B (73 GiB on one
# 96 GB GPU) got 28,900 tokens of context for about 110,000. vram.py keeps
# its 15 % pad for whether the model fits at all.
ENGINE_OVERHEAD_GIB = 5.0


def resolve(seq: int | None, window: int, rope_scaled: bool) -> tuple[int, int, str]:
    """(sequence length to size for, maxModelLen, error).

    `seq` is --seq (None when not given); `window` the model's
    max_position_embeddings."""
    if seq is None:
        return min(SIZING_SEQ, window), AUTO_MAX_MODEL_LEN, ""
    if seq < MIN_SEQ:
        return seq, seq, (f"--seq {seq} is too short to serve a request: use at least {MIN_SEQ} tokens "
                          f"(a prompt and its answer), or omit --seq for the model's full window.")
    if seq > window and not rope_scaled:
        return seq, seq, (
            f"--seq {seq:,} is longer than the model's context window ({window:,} tokens, "
            f"max_position_embeddings): vLLM refuses it at start. Use at most {window:,}, or omit --seq: "
            f"the model then gets its full window, as much of it as the node's KV cache holds.")
    return seq, seq, ""


def kv_replication(model, tp: int) -> float:
    """Copies of each token's KV cache a tensor-parallel group of `tp` GPUs
    holds: vLLM copies the KV heads when TP exceeds them, and an MLA latent
    sits whole on every rank."""
    tp = max(1, tp)
    attn = getattr(model, "attn", None)
    if attn is not None and attn.latent:
        return float(tp)
    kv_heads = getattr(model, "num_kv_heads", 0) or tp
    return tp / min(tp, kv_heads)


def kv_capacity_tokens(model, kv_q: str, total_vram_gb: float, *, weights_gb: float, engines: int = 1,
                       tp: int = 1, gpus: int = 1) -> int:
    """Tokens of KV cache one engine holds for one sequence: the GPU memory vLLM
    may use on its `gpus` GPUs, less the weights and ENGINE_OVERHEAD_GIB per GPU, shared among `engines`
    data-parallel engines of `tp` tensor-parallel GPUs each (kv_replication).
    Sliding-window layers hold at most their window."""
    from .vram import kv_bytes
    free = ((total_vram_gb * GPU_MEMORY_UTILIZATION - weights_gb - ENGINE_OVERHEAD_GIB * max(1, gpus)) * 1024 ** 3 / max(1, engines)
            / kv_replication(model, tp))
    if free <= 0:
        return 0
    attn = getattr(model, "attn", None)
    if attn is None:                                   # every layer full attention
        per_token = kv_bytes(model, kv_q, 1)
        return int(free / per_token) if per_token > 0 else 0
    elem = KV_BYTES[kv_q] * attn.elems_per_layer       # one token in one layer
    if attn.full_layers == 0:                          # only windows (or fixed state): past a full window any length fits
        if attn.window_layers == 0:
            return model.max_position
        tokens = int(free / (attn.window_layers * elem))
        return model.max_position if tokens >= attn.window else tokens
    # Past the window: full layers grow per token, window layers stay at `window`.
    tokens = int((free - attn.window_layers * attn.window * elem) / (attn.full_layers * elem))
    if tokens < attn.window:                           # the windows are not full yet: every layer grows
        tokens = int(free / ((attn.full_layers + attn.window_layers) * elem))
    return max(0, tokens)


def summary(window: int, capacity: int, sizing_seq: int) -> str:
    """One line: the context the deployment gets, for the operator."""
    sized = f"sized for {'an' if str(sizing_seq).startswith('8') else 'a'} {sizing_seq:,}-token sequence"
    if capacity >= window:
        return (f"context: the model's full window, {window:,} tokens (the KV cache holds about "
                f"{capacity:,}; instance {sized}).")
    return (f"context: about {capacity:,} of the model's {window:,} tokens (what the KV cache holds; vLLM "
            f"fits maxModelLen to it at start and logs the value; instance {sized}). For more, a larger "
            f"node, --kv-quant fp8, or --seq N to size for N.")
