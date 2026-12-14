"""Which precision a model is sized for, and what vLLM must be told to serve it.

The sizing and the manifest must agree. vLLM serves a checkpoint in the format
it is stored in, and from an unquantized checkpoint it can make exactly one
other weight format while loading (FP8, `--quantization fp8`). Any other
precision needs a checkpoint that is already quantized: it can be sized, as a
what-if, but not deployed from this checkpoint.
"""

from __future__ import annotations

from .catalog import WEIGHT_BYTES
from .model import ModelSpec

UNQUANTIZED = ("bf16", "fp16", "fp32")
# Weight formats vLLM makes from an unquantized checkpoint while loading
# (value: the endpoint's `quantization` field).
LOAD_TIME_WEIGHTS = {"fp8": "fp8"}
# KV-cache formats vLLM supports, by --kv-quant label (value: the endpoint's
# `kvCacheDtype` field; "" = vLLM's default, the model's dtype).
KV_CACHE_FLAGS = {"fp16": "", "bf16": "", "fp8": "fp8"}
# The vLLM flag each endpoint field turns into (to skip a field the user
# already passes as a raw flag).
FIELD_FLAGS = {"quantization": "--quantization", "kvCacheDtype": "--kv-cache-dtype"}


def weight_bytes(model: ModelSpec, weight_q: str) -> float:
    """Bytes the weights take at `weight_q`: the checkpoint's size on disk when
    it is stored in that format, else parameters x bytes per parameter."""
    if model.checkpoint_quant and weight_q == model.checkpoint_quant and model.checkpoint_bytes > 0:
        return float(model.checkpoint_bytes)
    return model.params * WEIGHT_BYTES[weight_q]


def resolve_weight_quant(model: ModelSpec, requested: str | None) -> str:
    """The --quant to size for. Raises ValueError with a message for the user."""
    if model.checkpoint_quant:
        if requested in (None, model.checkpoint_quant):
            return model.checkpoint_quant
        raise ValueError(
            f"{model.model_id} is already quantized ({model.checkpoint_quant_method}, sized as "
            f"{model.checkpoint_quant}); vLLM serves it in that format and cannot convert it to "
            f"{requested}. Drop --quant, or pick a checkpoint of this model in the precision you want.")
    if model.checkpoint_quant_method:
        if requested is None:
            raise ValueError(
                f"{model.model_id} is quantized with '{model.checkpoint_quant_method}', whose size the "
                f"recommender does not know. Pass --quant with its precision (e.g. --quant int4 for a "
                f"4-bit checkpoint).")
        return requested
    return requested or "bf16"


def is_stored_format(model: ModelSpec, weight_q: str) -> bool:
    """True when the checkpoint holds the weights in `weight_q` already."""
    if model.checkpoint_quant_method:
        return True                       # quantized: only its own format is allowed
    return weight_q in UNQUANTIZED


def deploy_problem(model: ModelSpec, weight_q: str, kv_q: str, short: bool = False) -> str | None:
    """Why a manifest sized for (weight_q, kv_q) would not match what vLLM
    loads; None when it does. `short`: one line, for the default output."""
    if short:
        return _deploy_problem_short(model, weight_q, kv_q)
    if not is_stored_format(model, weight_q) and weight_q not in LOAD_TIME_WEIGHTS:
        return (f"--quant {weight_q} is a what-if for {model.model_id}: vLLM cannot quantize this "
                f"unquantized checkpoint to {weight_q} while loading, so the node sized for it would run "
                f"out of memory. Deploy a pre-quantized checkpoint of the model in {weight_q} instead, or "
                f"use --quant fp8, which vLLM applies while loading.")
    if weight_q == "fp32" and not model.checkpoint_quant_method:
        return (f"--quant fp32 is a what-if for {model.model_id}: vLLM serves an unquantized checkpoint "
                f"in the dtype it is stored in (usually bf16), so the node sized for fp32 is twice as large "
                f"as needed. Drop --quant to size it as served.")
    if kv_q not in KV_CACHE_FLAGS:
        return (f"--kv-quant {kv_q} is a what-if: vLLM has no {kv_q} KV cache. Use --kv-quant fp8 or fp16.")
    return None


def _deploy_problem_short(model: ModelSpec, weight_q: str, kv_q: str) -> str | None:
    if not is_stored_format(model, weight_q) and weight_q not in LOAD_TIME_WEIGHTS:
        return (f"--quant {weight_q} is a what-if: vLLM cannot make {weight_q} from this checkpoint while loading. "
                f"Use a pre-quantized checkpoint in {weight_q}, or --quant fp8.")
    if weight_q == "fp32" and not model.checkpoint_quant_method:
        return "--quant fp32 is a what-if: vLLM serves the checkpoint as stored (usually bf16). Drop --quant."
    if kv_q not in KV_CACHE_FLAGS:
        return f"--kv-quant {kv_q} is a what-if: vLLM has no {kv_q} KV cache. Use --kv-quant fp8 or fp16."
    return None


def serving_fields(model: ModelSpec, weight_q: str, kv_q: str) -> dict[str, str]:
    """Endpoint fields that make vLLM serve what was sized: `quantization`,
    `kvCacheDtype`. Only those that differ from vLLM's defaults."""
    fields: dict[str, str] = {}
    if not is_stored_format(model, weight_q) and LOAD_TIME_WEIGHTS.get(weight_q):
        fields["quantization"] = LOAD_TIME_WEIGHTS[weight_q]
    if KV_CACHE_FLAGS.get(kv_q):
        fields["kvCacheDtype"] = KV_CACHE_FLAGS[kv_q]
    return fields


def suggest_quant_trials(model: ModelSpec, weight_q: str) -> list[tuple[str, str, bool]]:
    """Smaller weight formats to try when nothing fits: (flag, label,
    deployable from this checkpoint). None for a checkpoint already quantized."""
    if model.checkpoint_quant_method:
        return []
    trials: list[tuple[str, str, bool]] = []
    if weight_q in UNQUANTIZED:
        trials.append(("--quant fp8", "fp8", True))
    if weight_q != "int4":
        trials.append(("--quant int4", "int4", False))
    return trials
