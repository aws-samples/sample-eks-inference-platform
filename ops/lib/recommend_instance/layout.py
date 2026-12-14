"""The layout an option is deployed with: one answer for every place that shows it.

The recommender picks a tensor x pipeline split per instance (recommend.py).
A model's recipe can document its own layout for a GPU type (Ergo on 8x H200:
TP4 x DP2, two engines of four GPUs). The manifest carries the recipe's layout
when it fills the node, so the table, the JSON, the speed and the users
estimate must all be the recipe's too: deployed_layout() is that answer.

It also says how many sequences one engine runs at once: vLLM's
--max-num-seqs, from the flags the manifest passes (an --extra-arg, else the
recipe's), else vLLM's own default (the serving kinds set none,
platform/config/kro/*.yaml). Past that the requests queue: per-user speed of a
running answer stays the same and the time to the first token grows (Ergo +
DSpark on 8x H200, us-west-2 2026-12-06: ~32 tok/s each at 64, 128 and 256
users, TTFT 0.3 s, 3.4 s, 12.6 s).
"""

from __future__ import annotations

from dataclasses import dataclass

from .catalog import KV_BYTES
from .recipes import Layout, layout_extra_args, layout_for, recipe_extra_args
from .throughput import max_num_seqs

MAX_NUM_SEQS_FLAG = "--max-num-seqs"
KV_CACHE_DTYPE_FLAG = "--kv-cache-dtype"


@dataclass(frozen=True)
class Deployed:
    """Tensor x data x pipeline parallel as the manifest serves it."""

    tp: int
    dp: int = 1
    pp: int = 1
    max_seqs: int = 256              # sequences one engine runs at once (vLLM --max-num-seqs)
    max_seqs_source: str = "vLLM's default"
    kv_quant: str = "fp16"           # the KV cache dtype vLLM runs with
    recipe_layout: Layout | None = None   # the recipe's, when it applies (its flags and environment)

    @property
    def gpus(self) -> int:
        return self.tp * self.dp * self.pp

    @property
    def max_concurrent(self) -> int:
        """Sequences the deployment runs at once: per engine, times the engines."""
        return self.max_seqs * self.dp

    @property
    def label(self) -> str:
        """"TP4 × DP2", "TP8", "TP4 × PP2", "1 GPU"."""
        parts = [f"TP{self.tp}"] if self.tp > 1 else []
        if self.dp > 1:
            parts.append(f"DP{self.dp}")
        if self.pp > 1:
            parts.append(f"PP{self.pp}")
        return " × ".join(parts) or "1 GPU"


def flag_value(tokens: list[str] | tuple[str, ...], flag: str) -> str | None:
    """The value of the last `flag` in raw vLLM arguments (`--a 1` or `--a=1`)."""
    value = None
    for i, tok in enumerate(tokens):
        if tok == flag and i + 1 < len(tokens):
            value = tokens[i + 1]
        elif tok.startswith(flag + "="):
            value = tok.split("=", 1)[1]
    return value


def _int(value: str | None) -> int | None:
    try:
        n = int(str(value))
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def recipe_layout(recipe, opt, tp_pin: int | None = None) -> Layout | None:
    """The recipe's layout for the option's GPU type, when it fills the
    option's GPUs on one node (no pipeline stages), agrees with --tp, and its
    engines hold the model in the GPU memory (each data-parallel engine holds
    its own copy, but for the routed experts under expert parallelism)."""
    if recipe is None or getattr(opt, "pp_degree", 1) > 1:
        return None
    lay = layout_for(recipe, opt.instance.gpu, opt.total_gpus, tp_pin)
    vram = getattr(opt, "vram", None)
    if lay is None or vram is None:
        return lay
    ep = bool(getattr(recipe, "expert_parallel", False)) and lay.gpus > 1
    need = per_gpu_need_gb(vram.total_gb, vram.weights_gb, vram.model, Deployed(tp=lay.tp, dp=lay.dp), ep)
    return lay if need <= opt.instance.vram_gb * (1 - getattr(opt, "safety_margin", 0.10)) else None


def deployed_layout(opt, recipe=None, tp_pin: int | None = None, user_args: list[str] | tuple[str, ...] = (),
                    kv_quant: str = "fp16", kv_field_set: bool = False,
                    layout_override: Layout | None = None) -> Deployed:
    """How `opt` is deployed: the recipe's layout for its GPU type when it
    applies, else the option's own tensor x pipeline split. Idempotent: an
    option already carrying the layout gives the same answer.

    `user_args` are the --extra-arg tokens; `kv_field_set` is True when the
    manifest sets kvCacheDtype from --kv-quant (then a recipe flag is not
    passed). `layout_override` is a disaggregated pool's rendered layout."""
    lay = layout_override if layout_override is not None else recipe_layout(recipe, opt, tp_pin)
    if lay is not None:
        tp, dp, pp = lay.tp, lay.dp, 1
    else:
        tp, dp, pp = opt.tp_degree, max(1, getattr(opt, "dp_degree", 1)), opt.pp_degree
    user = list(user_args)
    from .recipes import flag_names
    user_flags = flag_names(user) | ({KV_CACHE_DTYPE_FLAG} if kv_field_set else set())
    passed = (user + layout_extra_args(lay, user_flags) if layout_override is not None
              else user + recipe_extra_args(recipe, user_flags, lay, opt.instance.gpu))
    seqs = _int(flag_value(passed, MAX_NUM_SEQS_FLAG))
    if seqs is None:
        seqs, source = max_num_seqs(opt.instance), "vLLM's default"
    else:
        source = "--extra-arg" if _int(flag_value(user, MAX_NUM_SEQS_FLAG)) else "the recipe"
    kv = kv_quant
    flagged = flag_value(passed, KV_CACHE_DTYPE_FLAG)
    if not kv_field_set and flagged in KV_BYTES:
        kv = flagged
    return Deployed(tp=tp, dp=dp, pp=pp, max_seqs=seqs, max_seqs_source=source, kv_quant=kv, recipe_layout=lay)


def weights_per_gpu_gb(weights_gb: float, model, lay: Deployed, expert_parallel: bool) -> float:
    """One GPU's share of the weights. Tensor and pipeline parallelism split
    everything; data-parallel engines each hold their own copy, except the
    routed experts under expert parallelism, which are split over all GPUs."""
    split = lay.tp * lay.pp
    if lay.dp <= 1:
        return weights_gb / split
    experts = 0.0
    if model is not None and getattr(model, "is_moe", False) and model.params:
        experts = (model.expert_params or 0.85 * model.params) / model.params
    expert_split = split * lay.dp if expert_parallel else split
    return weights_gb * (1.0 - experts) / split + weights_gb * experts / expert_split


def per_gpu_need_gb(total_need_gb: float, weights_gb: float, model, lay: Deployed, expert_parallel: bool) -> float:
    """GPU memory one GPU needs on this layout: its share of the weights, and of
    one engine's KV cache, activations and overhead; with the tensor-parallel
    pad recommend.py uses."""
    from .recommend import _tp_overhead
    rest = max(0.0, total_need_gb - weights_gb) / (lay.tp * lay.pp)
    return (weights_per_gpu_gb(weights_gb, model, lay, expert_parallel) + rest) * _tp_overhead(lay.tp)


def kv_field_is_set(model, weight_q: str, kv_q: str, user_args) -> bool:
    """Whether the manifest's kvCacheDtype field (from --kv-quant) is written."""
    from .precision import FIELD_FLAGS, serving_fields
    from .recipes import flag_names
    return "kvCacheDtype" in serving_fields(model, weight_q, kv_q) and \
        FIELD_FLAGS["kvCacheDtype"] not in flag_names(list(user_args))
