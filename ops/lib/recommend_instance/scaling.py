"""Fleet scaling: replica counts to serve N users, with optional per-user SLO."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .recommend import Option
from .throughput import per_user_tok_s
from .vram import VramEstimate


# --------------------------------------------------------------------------- #
# Fleet scaling                                                               #
# --------------------------------------------------------------------------- #

# --users is the peak number of concurrent users: a node is planned to its
# full capacity for them (--utilization below 1.0 leaves headroom on top).
DEFAULT_UTILIZATION_FACTOR = 1.0
DEFAULT_TARGET_TOK_S       = 0.0   # disabled by default — only enforce when user explicitly sets SLO


# A plan is usable when every user gets at least this decode speed: about
# reading speed (people read ~5-8 tokens/s; below ~10 a streamed answer feels
# stuck). Applied when no --target-tok-s is given: cheapest-fit skips slower
# options when a faster one exists, and --users N plans a fleet that holds it.
MIN_USABLE_TOK_S = 10.0
# The floor buys a faster option for at most this many times the price of the
# cheapest that fits (one user of a 150 GB model: not a $114/h 8x B200 node for
# a $12/h one that streams at ~6 tok/s; the output names the faster one).
MAX_FLOOR_PREMIUM = 2.5

# Workload presets fill what was not given: --avg-context, --target-tok-s and
# --users, and the prompt / answer lengths that set the prefill load. "users"
# are requests running at the same time, not people signed in.
#   avg_context   : tokens of KV per running sequence (prompt plus answer so far)
#   input_tokens  : prompt tokens per request (prefill)
#   output_tokens : answer tokens per request
#   target_tok_s  : per-user decode speed that feels right for the workload
# Revised 2026-12-05 (review): chat carries multi-turn history, code agents and
# IDE assistants send whole files, RAG users are as interactive as chat users.
WORKLOAD_PRESETS = {
    "chat": {
        "avg_context":   2048, "input_tokens": 1536, "output_tokens": 400,
        "target_tok_s":    20,     # streamed answers read comfortably at 15-25 tok/s
        "users":            4,
        "description": "Interactive chat: multi-turn history, streamed answers",
    },
    "rag": {
        "avg_context":   6144, "input_tokens": 6000, "output_tokens": 300,
        "target_tok_s":    20,
        "users":            8,
        "description": "Retrieval-augmented generation: long retrieved context, short grounded answers",
    },
    "code": {
        "avg_context":   8192, "input_tokens": 8000, "output_tokens": 500,
        "target_tok_s":    30,     # IDE streaming feels responsive from ~30 tok/s
        "users":            4,
        "description": "Code assistant / agent: whole files as context, fast streamed output",
    },
    "summarization": {
        "avg_context":   8192, "input_tokens": 8000, "output_tokens": 300,
        "target_tok_s":    10,     # latency tolerance is high
        "users":            8,
        "description": "Document summarization: long input documents, short summaries",
    },
    "batch": {
        "avg_context":   1024, "input_tokens": 768, "output_tokens": 256,
        "target_tok_s":     5,     # throughput dominates; latency does not matter
        "users":           64,
        "description": "Offline batch inference: maximize throughput, latency irrelevant",
    },
}
DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS = 768, 256

@dataclass(frozen=True)
class ScalingRecommendation:
    option:                    Option
    max_concurrency_per_inst:  int       # VRAM-limited max concurrent sequences
    effective_capacity:        int       # after utilization factor (and SLO if applicable)
    replicas:                  int
    fleet_cost_usd_h:          float
    utilization_factor:        float
    target_users:              int
    target_tok_s:              float = 0.0
    # PR 3: estimated per-user tok/s at the effective capacity. If this is
    # below target_tok_s, we capped effective_capacity downward so the per-
    # instance load actually meets the SLO.
    estimated_tok_s_per_user:  float = 0.0
    slo_capped:                bool  = False
    slo_unmet:                 bool  = False  # True if even concurrency=1 misses SLO

    @property
    def fleet_monthly_usd(self) -> float:
        return self.fleet_cost_usd_h * 730

    @property
    def sort_key(self) -> tuple:
        # Sort by total fleet cost — what the user actually pays. A single
        # expensive instance (over per-instance ceiling) may still be the
        # cheapest fleet option because it serves more concurrent users.
        # SLO-unmet options sink to the bottom — they can't actually meet
        # the throughput requirement at any concurrency. Out-of-cluster types
        # sink below those: the NodePools can never launch them. So do types
        # without a price in the region, which are likely not offered there.
        return (
            not self.option.in_cluster,
            self.option.no_regional_price,
            self.slo_unmet,
            self.fleet_cost_usd_h,
            self.replicas,
        )


def _max_concurrency_for_option(
    opt: Option,
    vram: VramEstimate,
    safety_margin: float,
) -> int:
    """Max concurrent sequences an instance can serve (VRAM-limited).

    Subtracts weights + activations + overhead from available VRAM, then divides
    by KV cache per sequence. This is the hard ceiling before vLLM starts queueing.

    With PP, each GPU holds 1/pp of the layers (weights AND KV cache); with TP,
    each GPU holds 1/tp of each layer's KV heads. The total KV cache per
    sequence is therefore divided by `total_sharding = tp × pp` when
    distributed across GPUs — which means a multi-GPU instance can hold
    `total_sharding ×` more concurrent sequences than a single GPU of the
    same model, beyond the obvious VRAM-budget gain.

    PR 5 — overhead consistency fix. Previously this function applied the 15%
    framework pad to (weights + activations) only, leaving KV cache un-padded.
    The fix applies the pad consistently across all three components, mirroring
    the `estimate_vram()` calculation. Algebra:
        avail = (1+pad) × (weights + activations + kv_budget)
        ⇒ kv_budget = avail/(1+pad) − weights − activations

    PR 7 (additional fix discovered during gemma-3-27b testing) — the per-seq
    KV cost was previously the full unsharded value, which heavily over-counted
    KV memory on PP/TP-sharded instances and made fleet recommendations
    massively over-provisioned (e.g. 13 replicas where 2 sufficed). KV cache
    in vLLM with vanilla TP/PP is sharded across the parallelism group, just
    like weights — so per-GPU per-seq KV = full_kv_per_seq / total_sharding.

    PR 8 (PagedAttention realism fix) — previously divided by `kv_per_seq_gb`
    (KV at FULL max_model_len), assuming every concurrent user fills the
    context cap. With vLLM's PagedAttention, KV is allocated per-token-in-flight
    rather than reserved up to max_model_len. Switching to `kv_per_active_seq_gb`
    (KV at the typical working context, default seq//4) brings concurrency math
    in line with measured behavior: in benchmarks, gemma-3-27b INT4 on a single
    L40S held 64 concurrent users at maxModelLen=4096 even though pre-fix v2
    would have predicted a hard cap of 16.
    """
    from .layout import weights_per_gpu_gb
    OVERHEAD_PAD = 0.15
    lay = opt.layout
    model = getattr(vram, "model", None)
    available_per_gpu = opt.instance.vram_gb * (1.0 - safety_margin)
    # One engine's GPUs (tp x pp): its share of the weights (data-parallel
    # engines hold their own copy, routed experts split under expert
    # parallelism) and of the activations.
    weights_per_gpu = weights_per_gpu_gb(vram.weights_gb, model, lay, opt.expert_parallel)
    activations_per_gpu = vram.activations_gb / (lay.tp * lay.pp)
    # Use the working-context KV (PagedAttention-realistic), not the
    # max-model-len worst case. Split across the pipeline stages and the
    # tensor-parallel GPUs, less what vLLM copies on every rank
    # (context.kv_replication: KV heads fewer than TP, an MLA latent).
    from .context import kv_replication
    per_seq_kv = vram.kv_per_active_seq_gb if vram.kv_per_active_seq_gb > 0 else vram.kv_per_seq_gb
    kv_per_seq_per_gpu = per_seq_kv * kv_replication(model, lay.tp) / (lay.tp * lay.pp)

    kv_budget = (
        available_per_gpu / (1.0 + OVERHEAD_PAD)
        - weights_per_gpu
        - activations_per_gpu
    )
    if kv_budget <= 0 or kv_per_seq_per_gpu <= 0:
        return 0
    engines = max(1, lay.dp)
    by_memory = max(1, int(kv_budget / kv_per_seq_per_gpu)) * engines
    # vLLM runs at most max_num_seqs sequences per engine (--max-num-seqs:
    # the manifest's, else vLLM's default) and queues the rest.
    limit = (opt.step.max_seqs if opt.step is not None else lay.max_seqs) * engines
    return min(by_memory, limit)


@dataclass(frozen=True)
class UsersAtOnce:
    """What one replica serves at the same time."""
    users:    int       # users it serves at once with at least the speed floor each
    speed:    float     # per-user tok/s at that many users
    one_user: float     # tok/s for one user
    at_cap:   bool      # `users` is the most it runs at once (--max-num-seqs x engines, or the KV cache)


def users_for(speed, cap: int, floor: float) -> UsersAtOnce:
    """The most users one replica runs at once, at most `cap` (vLLM's
    running-sequence limit or the KV cache), while each gets `floor` tok/s on
    the speed curve `speed(users)`: what fleet sizing plans with."""
    cap = max(1, cap)
    one = speed(1)
    if floor <= 0 or speed(cap) >= floor:
        return UsersAtOnce(cap, speed(cap), one, True)
    if one < floor:
        return UsersAtOnce(1, one, one, False)
    lo, hi = 1, cap          # speed(lo) >= floor > speed(hi); speed falls with users
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if speed(mid) >= floor else (lo, mid)
    return UsersAtOnce(lo, speed(lo), one, False)


def _slo_capacity(single_stream_tok_s: float, target_tok_s: float,
                  vram_capacity: int, step=None) -> tuple[int, bool, bool]:
    """Return (slo_capacity, was_capped, was_unmet) for a per-instance SLO.

    The largest concurrency at which per_user_tok_s(N) >= target_tok_s
    (users_for). If even a single stream misses the SLO, returns (1, False,
    True) so callers know this instance type cannot meet it at any load.
    """
    if target_tok_s <= 0 or single_stream_tok_s <= 0:
        return vram_capacity, False, False
    if single_stream_tok_s < target_tok_s:
        return 1, False, True
    u = users_for(lambda n: per_user_tok_s(single_stream_tok_s, n, step), vram_capacity, target_tok_s)
    return u.users, u.users < vram_capacity, False


def compute_scaling(
    opts:               list[Option],
    vram:               VramEstimate,
    target_users:       int,
    utilization_factor: float,
    safety_margin:      float,
    target_tok_s:       float = 0.0,
) -> list[ScalingRecommendation]:
    """For each viable option, compute how many replicas are needed to serve target_users.

    When target_tok_s > 0, the per-instance effective capacity is capped to
    the concurrency at which the per-user decode throughput meets the SLO.
    This means cheaper-but-slow GPUs require more replicas to hit the same SLO
    that an expensive-but-fast GPU clears on a single replica.
    """
    results: list[ScalingRecommendation] = []

    for opt in opts:
        max_conc = _max_concurrency_for_option(opt, vram, safety_margin)
        if max_conc < 1:
            continue

        # Step 1: VRAM-limited capacity, with utilization burst headroom.
        vram_capacity = max(1, int(max_conc * utilization_factor))

        # Step 2: SLO-limited capacity. Take the more restrictive of the two.
        slo_cap, slo_capped, slo_unmet = _slo_capacity(
            opt.single_stream_tok_s, target_tok_s, vram_capacity, opt.step,
        )
        effective = min(vram_capacity, slo_cap) if target_tok_s > 0 else vram_capacity

        replicas = math.ceil(target_users / max(1, effective))
        fleet_cost = replicas * opt.price_usd_h

        # Compute the actual per-user tok/s the fleet would deliver at the
        # planned concurrency (effective capacity is the per-instance load).
        # Per-user speed at the fleet's real load: the users spread over the replicas.
        load = max(1, math.ceil(target_users / replicas))
        est_tok_s = (
            per_user_tok_s(opt.single_stream_tok_s, load, opt.step)
            if opt.single_stream_tok_s > 0 else 0.0
        )

        results.append(ScalingRecommendation(
            option=opt,
            max_concurrency_per_inst=max_conc,
            effective_capacity=effective,
            replicas=replicas,
            fleet_cost_usd_h=fleet_cost,
            utilization_factor=utilization_factor,
            target_users=target_users,
            target_tok_s=target_tok_s,
            estimated_tok_s_per_user=est_tok_s,
            slo_capped=slo_capped,
            slo_unmet=slo_unmet,
        ))

    results.sort(key=lambda r: r.sort_key)
    return results
