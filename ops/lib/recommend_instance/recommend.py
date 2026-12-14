"""Option model and the core instance recommender (VRAM fit + parallelism + price)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .catalog import (
    CATALOG_PRICING_REGION,
    INSTANCES,
    TIME_SLICE_REPLICAS,
    TP_DEGREES,
    Instance,
    _quant_compat_warning,
    nodepool_refusal,
)
from .catalog import region_offers
from .model import ModelSpec
from .precision import weight_bytes
from .throughput import StepProfile, per_user_tok_s, single_stream_decode_tok_s, step_profile


if TYPE_CHECKING:
    from .layout import Deployed
    from .vram import VramEstimate

# --------------------------------------------------------------------------- #
# Recommendation                                                              #
# --------------------------------------------------------------------------- #

@dataclass
class Option:
    instance:           Instance
    tp_degree:          int
    pp_degree:          int      # pipeline-parallel stages (1 = no PP)
    per_gpu_need_gb:    float
    headroom_gb:        float
    price_usd_h:        float    # effective price (from Pricing API or fallback)
    nodepool:           str      # "gpu-inference" | "gpu-shared" | "out-of-cluster"
    shared_eligible:    bool     # can legitimately use gpu-shared time-slicing
    over_price_ceiling: bool
    # Throughput estimates (PR 2): single-stream is ceiling, per-user reflects
    # the user's --users concurrency setting.
    single_stream_tok_s: float = 0.0
    per_user_tok_s_at_users: float = 0.0
    speculative:        bool = False   # served with the recipe's speculative decoding (its speed includes it)
    # Quant compatibility (PR 4): None when fully supported, str warning otherwise.
    quant_warning:      str | None = None
    # True when the Pricing API has no price for the type in the requested
    # region (it is very likely not offered there); price_usd_h is then the
    # static us-east-1 price.
    no_regional_price:  bool = False
    notes:              list[str] = field(default_factory=list)
    # A recipe layout's data parallelism (1 = none): engines of tp_degree GPUs.
    dp_degree:          int = 1
    # The cost of one decode step (throughput.step_profile): per-user speed at
    # any load comes from it.
    step:               "StepProfile | None" = None
    # Served with expert parallelism (the recipe's), and the layout the
    # manifest carries (layout.deployed_layout; None: the fields above as is).
    expert_parallel:    bool = False
    deployed:           "Deployed | None" = None
    # What it was sized for (vram.VramEstimate) and the GPU memory left unused,
    # so a recipe's layout is applied only where it fits (layout.recipe_layout).
    vram:               "VramEstimate | None" = None
    safety_margin:      float = 0.10

    @property
    def total_gpus(self) -> int:
        return self.tp_degree * self.pp_degree * max(1, self.dp_degree)

    @property
    def layout(self) -> "Deployed":
        """The deployed layout (layout.Deployed): what the manifest serves."""
        if self.deployed is not None:
            return self.deployed
        from .layout import Deployed
        from .throughput import max_num_seqs
        seqs = self.step.max_seqs if self.step is not None else max_num_seqs(self.instance)
        return Deployed(tp=self.tp_degree, dp=max(1, self.dp_degree), pp=self.pp_degree, max_seqs=seqs)

    @property
    def parallelism_label(self) -> str:
        """The deployed layout ("TP4 × DP2", "TP8"); "" on one GPU."""
        return "" if self.total_gpus == 1 else self.layout.label

    @property
    def in_cluster(self) -> bool:
        return self.nodepool != "out-of-cluster"

    @property
    def amortised_price_usd_h(self) -> float | None:
        if self.shared_eligible and self.total_gpus == 1:
            return self.price_usd_h / TIME_SLICE_REPLICAS
        return None

    @property
    def sort_key(self) -> tuple:
        # Prefer: in-cluster, priced in the region, quant-compatible, below
        # ceiling, lowest price, fewest GPUs.
        # In-cluster comes first: a type the NodePools refuse can never launch,
        # so it must not be recommended while any in-cluster type fits. Then a
        # type without a regional price: it is likely not offered there, and its
        # us-east-1 price must not win the ranking.
        return (
            not self.in_cluster,
            self.no_regional_price,
            self.quant_warning is not None,
            self.over_price_ceiling,
            self.price_usd_h,
            self.total_gpus,
        )


def _parallelism_notes(inst: Instance, tp: int, pp: int, dp: int) -> list[str]:
    """How the GPUs are split, in words: ["tensor-parallel across 4 GPUs
    (NVLink)", "2 data-parallel copies"]."""
    notes = []
    if tp > 1 and pp > 1:
        notes.append(f"TP={tp} × PP={pp} across {tp * pp} GPUs")
    elif pp > 1:
        notes.append(f"pipeline-parallel across {pp} GPUs")
    elif tp > 1:
        notes.append(f"tensor-parallel across {tp} GPUs" + (" (NVLink)" if inst.has_nvlink else " (PCIe)"))
    if dp > 1:
        notes.append(f"{dp} data-parallel copies")
    return notes


def _tp_overhead(tp: int) -> float:
    """Multiplicative pad for tensor-parallel activation duplication and comm buffers."""
    return 1.0 if tp == 1 else 1.0 + 0.05 * math.log2(tp)


def _classify_nodepool(
    inst:              Instance,
    tp:                int,
    per_gpu_need_gb:   float,
    safety_margin:     float,
) -> tuple[str, bool]:
    """Which NodePool can schedule this instance, and is it shared-eligible?

    Returns (nodepool, shared_eligible). The NodePool requirements in
    terraform/30.eks/30.cluster/karpenter/gpu-{inference,shared}.yaml are
    mirrored by catalog.nodepool_refusal().

    Shared eligibility requires that TIME_SLICE_REPLICAS copies of the model
    fit within the GPU's memory budget, because NVIDIA time-slicing shares
    compute but NOT memory — all co-tenants compete for the same VRAM.
    """
    # gpu-inference: any NVIDIA G or P instance, minus the excluded families
    # and generations. It serves both single- and multi-GPU cases (when
    # TP == num_gpus and > 1, we need the whole dedicated node).
    if nodepool_refusal(inst, "gpu-inference") is not None:
        return "out-of-cluster", False

    # gpu-shared: single-GPU G-family NVIDIA where TIME_SLICE_REPLICAS copies fit.
    available_per_slice = inst.vram_gb * (1.0 - safety_margin) / TIME_SLICE_REPLICAS
    shared_eligible = (
        nodepool_refusal(inst, "gpu-shared") is None
        and per_gpu_need_gb <= available_per_slice
    )
    return "gpu-inference", shared_eligible


def _valid_parallelism_configs(
    inst: Instance,
    num_heads: int,
    tp_pin: int | None,
) -> list[tuple[int, int, int]]:
    """Generate valid (tp, pp, dp) layouts for an instance, respecting vLLM constraints.

    Rules from https://docs.vllm.ai/en/latest/serving/parallelism_scaling/:
    - TP: num_attention_heads must be evenly divisible by tp_degree
    - PP: splits model along layer boundaries (no head constraint)
    - TP × PP × DP must equal the instance's GPU count (DP: engine copies)

    Returns ALL valid configurations unsorted. Selection between configs is
    done by `_best_config_for_instance` based on predicted throughput at the
    user's target concurrency — not by a hardcoded interconnect heuristic.
    Earlier versions of this function preferred TP on NVLink and PP on PCIe;
    that was a rule of thumb. With the calibrated throughput model we can
    just compute and pick.
    """
    n = inst.num_gpus
    if n == 1:
        if tp_pin is not None and tp_pin != 1:
            return []
        return [(1, 1, 1)]

    configs: list[tuple[int, int, int]] = []

    # Enumerate all factorizations of num_gpus into tp × pp
    for tp in TP_DEGREES:
        if tp > n:
            break
        if n % tp != 0:
            continue
        pp = n // tp
        # TP constraint: attention heads must be divisible by tp
        if tp > 1 and num_heads % tp != 0:
            continue
        # If user pinned TP, only allow that exact value
        if tp_pin is not None and tp != tp_pin:
            continue
        configs.append((tp, pp, 1))

    # Inside a node, pipeline stages only when tensor parallelism cannot use
    # the GPUs (attention heads that do not divide): stages run one after the
    # other, and spread the weights over the same GPUs as tensor parallelism.
    # (Qwen4-35B-A3B got PP8 on a B200 node, 2026-12-06.) An explicit --tp
    # keeps the layout it asks for.
    if tp_pin is None and any(pp == 1 for _, pp, _ in configs):
        return [c for c in configs if c[1] == 1]
    # Heads that do not divide: copies of the model on the GPUs tensor
    # parallelism can use (data parallel), which serve more users than stages
    # and one user as fast; stages only for a model the copies do not fit
    # (find_options checks). Qwen2.5-0.5B (14 heads) got PP8 on an 8-GPU node.
    if tp_pin is None:
        configs += [(tp, 1, n // tp) for tp, _, _ in configs]
    return configs


def _best_config_for_instance(
    inst:       Instance,
    model:      ModelSpec,
    weight_q:   str,
    kv_q:       str,
    configs:    list[tuple[int, int, int]],
    users:      int,
) -> tuple[int, int, int] | None:
    """The (tp, pp, dp) config with the best per-user speed at the target
    concurrency (the step model decides between TP and PP, not an
    interconnect rule). Ties: fewer coordinating ranks, then the larger TP.
    None when there is no valid config."""
    if not configs:
        return None
    if len(configs) == 1:
        return configs[0]

    def score(cfg: tuple[int, int, int]) -> tuple[float, int, int]:
        tp, pp, dp = cfg
        ss = single_stream_decode_tok_s(inst, model, weight_q, tp * pp, shared_mode=False, kv_q=kv_q,
                                        tp_degree=tp, pp_degree=pp)
        speed = per_user_tok_s(ss, max(1, users), step_profile(inst, model, weight_q, kv_q, tp=tp, pp=pp, dp=dp))
        return speed, -(tp + pp), tp            # ties: less coordination, then the larger TP
    return max(configs, key=score)


def host_memory_required_gib(model: ModelSpec, weight_q: str) -> int:
    """Host memory a node needs for the model's pod: workerMemory (the weights
    plus 4 GiB: vLLM stages them through host memory while loading, at least
    8 GiB) and 4 GiB for Kubernetes and the system."""
    return max(8, math.ceil(weight_bytes(model, weight_q) / (1024 ** 3) + 4)) + 4


def find_options(
    total_need_gb:      float,
    num_heads:          int,
    tp_pin:             int | None,
    require_in_cluster: bool,
    safety_margin:      float,
    prices:             dict[str, float | None],
    max_price:          float,
    # Extra context needed for throughput + quant-compat (added in PR 2 / PR 4):
    model:              ModelSpec | None = None,
    weight_q:           str = "bf16",
    kv_q:               str = "fp16",
    users:              int = 1,
    context:            int = 1024,       # tokens of KV per running sequence (the workload's average)
    input_tokens:       int = 0,          # prompt / answer per request (prefill load; 0: not counted)
    output_tokens:      int = 0,
    vram:               "VramEstimate | None" = None,   # the estimate total_need_gb comes from
    pod_cpu:            int | None = None,   # cores the serving kind requests (default: VLLMEndpoint's)
) -> list[Option]:
    from . import cpu
    pod_cpu = cpu.KIND_DEFAULT_CPU["VLLMEndpoint"] if pod_cpu is None else pod_cpu
    options: list[Option] = []

    for inst in INSTANCES:
        if not region_offers(inst):
            continue    # the region in use does not offer it
        available = inst.vram_gb * (1.0 - safety_margin)
        # Per-GPU VRAM: weights sharded over an engine's GPUs (TP shards layers,
        # PP shards layer groups; each data-parallel copy holds its own). KV
        # cache and activations are per-stage.
        configs = [c for c in _valid_parallelism_configs(inst, num_heads, tp_pin)
                   if total_need_gb / (c[0] * c[1]) * _tp_overhead(c[0]) <= available]
        if any(pp == 1 for _, pp, _ in configs):
            configs = [c for c in configs if c[1] == 1]   # copies fit: no stages
        if not configs:
            continue

        # Pick the (tp, pp) config that maximizes per-user throughput at the
        # target concurrency. This is what makes v2 a true optimizer rather
        # than a heuristic-driven recommender. When `model` is None (no
        # context), fall back to the natural TP=gpuCount choice.
        if model is not None:
            selected = _best_config_for_instance(
                inst, model, weight_q, kv_q, configs, users,
            )
            if selected is None:
                continue
            tp, pp, dp = selected
        else:
            tp, pp, dp = configs[0]
        per_gpu = (total_need_gb / (tp * pp)) * _tp_overhead(tp)

        # Host RAM check — the worker pod requests workerMemory ≈ weights+4 GiB
        # of host RAM (vLLM stages weights through CPU during init). The
        # instance must have enough host RAM after the K8s system reservation
        # and daemonsets (~4 GiB). Use a 4 GiB safety buffer above the
        # workerMemory request.
        if model is not None and inst.mem_gb < host_memory_required_gib(model, weight_q):
            continue   # instance can't host the worker pod even before scheduling overhead
        # The pod requests its kind's workerCpu (the RGD default, 4 for a
        # VLLMEndpoint); a node that cannot give it that many cores never runs
        # it (a 4-vCPU g6.xlarge has 3.9 allocatable; Karpenter launched an
        # 8-vCPU g7.2xlarge instead, 2026-12-08).
        if model is not None and cpu.pod_cpu_cap(inst.vcpu) < pod_cpu:
            continue

        nodepool, shared_eligible = _classify_nodepool(
            inst, tp, per_gpu, safety_margin,
        )
        if require_in_cluster and nodepool == "out-of-cluster":
            continue

        # A None price: the Pricing API has none for this type in the region
        # (see pricing.resolve_prices). Rank it on the static price, flagged.
        price = prices.get(inst.name, inst.price_usd_h)
        no_regional_price = price is None
        if price is None:
            price = inst.price_usd_h
        over_ceiling = price > max_price

        notes = _parallelism_notes(inst, tp, pp, dp)
        if nodepool == "out-of-cluster":
            notes.append("not covered by Karpenter NodePools "
                         f"(gpu-inference requires {nodepool_refusal(inst, 'gpu-inference')})")
        if no_regional_price:
            notes.append("no price in the requested region — may not be offered there "
                         f"(${price:.2f}/hr is the {CATALOG_PRICING_REGION} price)")
        if inst.needs_capacity_block:
            notes.append("procure via EC2 Capacity Block — set "
                         "gpu_capacity_reservation_ids in tfvars")
        if over_ceiling:
            notes.append(f"${price:.2f}/hr exceeds --max-price ${max_price:.2f}")

        # PR 2: throughput estimate. Always compute DEDICATED throughput —
        # fleet scaling and SLO checks need the full-bandwidth figure.
        # Shared-mode throughput (÷ TIME_SLICE_REPLICAS) is only relevant for
        # display when the user deploys a single model with `shared: true`;
        # that's handled in the presentation layer, not here.
        single_stream = 0.0
        per_user_at_users = 0.0
        step = None
        if model is not None:
            single_stream = single_stream_decode_tok_s(
                inst, model, weight_q, tp * pp,
                shared_mode=False, kv_q=kv_q,
                tp_degree=tp, pp_degree=pp,
            )
            step = step_profile(inst, model, weight_q, kv_q, tp=tp, pp=pp, dp=dp, context=context,
                                input_tokens=input_tokens, output_tokens=output_tokens)
            per_user_at_users = per_user_tok_s(single_stream, max(1, users), step)

        # PR 4: quant ↔ hardware compatibility check.
        quant_warn = _quant_compat_warning(inst, weight_q, kv_q)
        if quant_warn:
            notes.append(f"⚠ {quant_warn}")

        options.append(Option(
            step=step,
            instance=inst,
            tp_degree=tp,
            pp_degree=pp,
            dp_degree=dp,
            per_gpu_need_gb=per_gpu,
            headroom_gb=inst.vram_gb - per_gpu,
            price_usd_h=price,
            nodepool=nodepool,
            shared_eligible=shared_eligible,
            over_price_ceiling=over_ceiling,
            single_stream_tok_s=single_stream,
            per_user_tok_s_at_users=per_user_at_users,
            quant_warning=quant_warn,
            no_regional_price=no_regional_price,
            notes=notes,
            vram=vram,
            safety_margin=safety_margin,
        ))

    options.sort(key=lambda o: o.sort_key)
    return options


def apply_deployed_layouts(opts: list[Option], recipe, model: ModelSpec, weight_q: str, kv_q: str,
                           users: int, tp_pin: int | None = None, *, user_args: tuple[str, ...] = (),
                           vram=None, kind: str | None = None) -> list[Option]:
    """Options as the manifest serves them (layout.deployed_layout): the
    recipe's layout for their GPU type when it applies, one engine of `tp`
    GPUs per data-parallel rank, and every engine's running-sequence limit
    (--max-num-seqs). A single stream runs on one engine, so it gets that
    engine's bandwidth, not the node's (Ergo on 8x H200, TP4 x DP2: TP8
    overstated it about 1.7x); the users beyond the limit queue.

    For `kind="LLMDDisaggEndpoint"`, the decode pool's rendered layout is the
    one that answers users (it holds the sessions); the manifest carries both
    roles' layouts."""
    from . import vllm_recipes
    from .layout import deployed_layout, kv_field_is_set
    kv_set = kv_field_is_set(model, weight_q, kv_q, user_args)
    out = []
    for o in opts:
        role_layout = None
        role_ep = None
        if kind == "LLMDDisaggEndpoint":
            disagg = vllm_recipes.disaggregated_for(recipe, model.model_id, o.instance.gpu)
            fits = (disagg is not None
                    and (tp_pin is None or (disagg.prefill.tp == tp_pin
                                            and disagg.decode.tp == tp_pin))
                    and max(disagg.prefill.gpus, disagg.decode.gpus) <= o.instance.num_gpus)
            if fits:
                role_layout = disagg.decode
                role_ep = disagg.decode_expert_parallel
        lay = deployed_layout(o, recipe, tp_pin, user_args, kv_q, kv_set, layout_override=role_layout)
        out.append(_deployed(o, lay, recipe, model, weight_q, users, vram, expert_override=role_ep))
    return out


def _deployed(o: Option, lay, recipe, model: ModelSpec, weight_q: str, users: int, vram,
              expert_override: bool | None = None) -> Option:
    """One option on its deployed layout: speed, memory per GPU, sequence limit."""
    from dataclasses import replace

    from .layout import per_gpu_need_gb
    # The manifest sets expertParallel from the recipe on more than one GPU,
    # with or without a documented layout (render.build_endpoint_yaml). A
    # disaggregated role carries its own.
    ep = (bool(getattr(recipe, "expert_parallel", False)) if expert_override is None else expert_override) \
        and lay.gpus > 1
    base = o.step
    ss, step, per_gpu = o.single_stream_tok_s, base, o.per_gpu_need_gb
    if (lay.recipe_layout is not None or ep != o.expert_parallel) and model is not None:
        ss = single_stream_decode_tok_s(o.instance, model, weight_q, lay.tp, shared_mode=False, kv_q=lay.kv_quant,
                                        tp_degree=lay.tp, pp_degree=lay.pp, expert_parallel=ep)
        step = step_profile(o.instance, model, weight_q, lay.kv_quant, tp=lay.tp, pp=lay.pp, dp=lay.dp,
                            context=base.context if base else 1024, expert_parallel=ep,
                            input_tokens=base.input_tokens if base else 0,
                            output_tokens=base.output_tokens if base else 0)
        if vram is not None:
            per_gpu = per_gpu_need_gb(vram.total_gb, vram.weights_gb, model, lay, ep)
    if step is not None:
        step = replace(step, max_seqs=lay.max_seqs)
    speed = per_user_tok_s(ss, max(1, users), step) if model is not None else o.per_user_tok_s_at_users
    # The notes say how the GPUs are split as deployed (a recipe's DP8 is not
    # the option's own TP8).
    own = _parallelism_notes(o.instance, o.tp_degree, o.pp_degree, max(1, o.dp_degree))
    notes = _parallelism_notes(o.instance, lay.tp, lay.pp, lay.dp) + [n for n in o.notes if n not in own]
    return replace(o, tp_degree=lay.tp, dp_degree=lay.dp, pp_degree=lay.pp, single_stream_tok_s=ss, step=step,
                   expert_parallel=ep, deployed=lay, per_gpu_need_gb=per_gpu, notes=notes,
                   headroom_gb=o.instance.vram_gb - per_gpu, per_user_tok_s_at_users=speed)
