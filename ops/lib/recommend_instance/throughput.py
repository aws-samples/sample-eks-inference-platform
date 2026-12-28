"""Bandwidth-aware decode throughput model (single-stream + concurrency decay)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .catalog import (
    TIME_SLICE_REPLICAS,
    WEIGHT_BYTES,
    Instance,
    _quant_compat_warning,
)
from .model import ModelSpec
from .precision import weight_bytes


# --------------------------------------------------------------------------- #
# Throughput model (PR 2)                                                     #
#                                                                             #
# Decode is HBM-bandwidth-bound: each generated token requires streaming the  #
# active model parameters from HBM through compute. Single-stream tok/s ≈     #
# kernel_efficiency × HBM_bandwidth / active_param_bytes. With concurrency,   #
# vLLM batches reads via continuous batching, so per-user tok/s decays as     #
# roughly 1/sqrt(N) until the saturation batch size, then ~1/N. Estimates are #
# first-order (±25%); validate with `vllm bench serve`.                       #
# --------------------------------------------------------------------------- #

# Empirical kernel efficiency factor — accounts for non-ideal HBM utilization,
# attention compute on KV cache (not just weight read), kernel launch overhead,
# and small allocator/fragmentation losses.
#
# Validated against vllm bench on AWQ INT4 gemma-3-27b on L40S (May 2026):
# measured ~0.56 effective bandwidth utilization, matching the int4 entry below.
#
# Lower for quantized formats (dequant overhead on the kernel path); higher for
# native dtypes (FP8 on Hopper hits very high MBU per NVIDIA spec).
DECODE_KERNEL_EFFICIENCY_BY_DTYPE = {
    "fp32":  0.70,
    "fp16":  0.65,
    "bf16":  0.65,   # Calibrated from real bench (A: gemma-3-1b on L4 = 0.65, B: SmolLM3-3B on L40S = 0.67)
    "fp8":   0.80,   # Hopper/Ada native fp8 — high MBU (not yet measured)
    "int8":  0.65,
    "int4":  0.55,   # Validated: AWQ INT4 gemma-3-27b on L40S measured 0.56
    "gptq4": 0.55,
    "awq4":  0.55,
    "nf4":   0.50,   # bitsandbytes 4-bit, slightly slower kernel
    # MXFP4: Marlin-style dequant on Ampere/Hopper ≈ int4 kernels; on
    # Blackwell it's native FP4 tensor-core (closer to fp8's MBU). Single
    # table value keeps the model simple — 0.55 is the conservative floor.
    "mxfp4": 0.55,
    "nvfp4": 0.55,   # the same kernels' class as MXFP4 (not measured separately)
}

# The RTX PRO Blackwell cards (compute capability 12.0) run MXFP4 at about half
# the step model's speed: NemoChonk-Nano on one RTX PRO 6000 measured 77 tok/s
# for one user (121 estimated) and 82 with MTP (163); vLLM ran its MXFP4
# experts with Marlin, not the B200/B300 FP4 kernels (bench, 2026-12-20). With
# half the efficiency: 77 and 97. Not separated: the kernels or the GDDR7.
RTX_PRO_GPUS = ("RTX PRO",)
RTX_PRO_SLOW_DTYPES = frozenset({"mxfp4"})
RTX_PRO_SLOW_FACTOR = 0.5

# Backwards-compat default (used if dtype not in table).
DECODE_KERNEL_EFFICIENCY = 0.70

# Multi-GPU parallelism: the time one engine step spends communicating.
#
# Tensor parallelism all-reduces after the attention and the MLP of every
# layer: per decoded token that is ~2 x layers small messages, a fixed cost
# per layer whatever the model's size (until 2026-12-05 a fixed share of the
# speed: PCIe TP2 0.5, TP4 0.25, fitted to one small model where this cost
# dominates; two GPUs then came out no faster than one).
#   NVLink: gemma-3-12b (48 layers) TP4 on A100 measured 87 tok/s against a
#           4.6-6.0 ms weight read: 0.13 ms per layer.
#   PCIe:   no measurement here; NCCL's small all-reduce over PCIe is ~1.5x
#           NVLink's latency: 0.20 ms per layer (an estimate).
# Fitted jointly on six clean benchmark runs, three GPU generations, nothing
# else on the model (us-west-2 / Stockholm, 2026-12-05/06), per-user decode at
# 1 / 8 / 32 / 64 users: gpt-oss-120b, Qwen3-30B-A3B (1 x H100), Qwen4-35B-A3B
# (1 x B200), Llama-3.3-70B FP8 (8 x H100, TP8), Amazon-FMR/Ergo on 8 x H200
# (TP4 x DP2, expert parallel) and 8 x B300 (TP8, expert parallel). In stages,
# each constant where it is identifiable: the single-GPU MoE runs give the MoE
# terms (no communication), the dense TP8 run Hopper's all-reduce, Ergo the
# expert-parallel exchange. All 24 points within 27%. Leave-one-out (fit on
# two single-GPU MoE models, predict the third): within 35% for a model not
# measured, which is the band new-model states (SPEED_UNCERTAINTY).
# (Earlier fits used Ergo alone, CPU-starved and sharing its GPUs.)
#   TP all-reduce per layer, NVLink, by GPU generation: Ampere 0.13 ms
#   (gemma-3-12b TP4 on A100, as before), Hopper 0.06 ms (the Llama).
#   Blackwell: the one measurement is Ergo on B300 with expert parallelism,
#   0.08 ms per layer for both exchanges (DeepGEMM MegaMoE fuses dispatch and
#   combine into the MoE kernel). Its all-reduce is taken as Hopper's (NVLink 5
#   is no slower than NVLink 4; not measured on a dense model) and the rest,
#   0.02 ms, as its expert-parallel exchange. Until 2026-12-09 the whole 0.08
#   ms went on every Blackwell TP layer, and a dense model on 8 x B300 came out
#   slower than on 8 x H200.
#   PCIe: 0.20 ms (an estimate).
TP_LAYER_LATENCY_S = {True: 0.13e-3, False: 0.20e-3}       # by has_nvlink (other GPU generations)
TP_LAYER_LATENCY_BY_ARCH = {"Ampere": 0.13e-3, "Hopper": 0.06e-3, "Blackwell": 0.06e-3}   # NVLink
# Expert parallelism's all-gather + reduce-scatter per MoE layer: Hopper 0.21
# ms (Ergo on H200, allgather_reducescatter); Blackwell 0.02 ms (above).
EP_LAYER_LATENCY_S = 0.21e-3
EP_LAYER_LATENCY_BY_ARCH = {"Hopper": 0.21e-3, "Blackwell": 0.02e-3}
# Tensor parallel across nodes (a recipe's multi_node_tp/tep): every layer's
# all-reduces cross EFA instead of NVLink. Not measured on this platform: an
# assumption from NCCL's small-message all-reduce latency over EFA (tens of
# microseconds each, two per layer), set high so the estimate does not
# overstate the speed. Expert parallelism adds its all-to-all across nodes.
INTER_NODE_TP_LAYER_LATENCY_S = 0.25e-3
INTER_NODE_EP_LAYER_LATENCY_S = 0.40e-3
# An MoE step's fixed work (router, top-k, token permute and unpermute,
# grouped-GEMM launches): 3.75 ms. A small-active MoE's step is mostly this.
# Per step, not per layer: per layer generalised worse to the model left out
# (Qwen3-30B-A3B's 48 layers would have cost more than its whole step).
MOE_STEP_OVERHEAD_S = 3.75e-3
# No engine step is faster than this, whatever the weights: kernel launches
# and their gaps, sampling and scheduling. Published batch-1 decode with vLLM:
# Qwen2.5-0.5B on one A100 3.2 ms per token (311.6 tok/s, vLLM 0.6.3; Qwen's
# speed benchmark); Llama-3.2-1B on one H100 about 2.5x slower than a
# megakernel that runs it in under 1 ms (Hazy Research, 2025-05). The
# bandwidth alone gave a 0.5B model 0.45 ms on an H100 (2,200 tok/s). 2 ms is
# under both, for newer vLLM.
MIN_STEP_S = 2.0e-3
# Expert weights stream at 1.40 of the dense kernels' efficiency, with or
# without expert parallelism (the fit's upper bound: the dense figure is a
# conservative floor for MXFP4 and BF16 expert GEMMs).
MOE_EXPERT_EFFICIENCY = 1.40
MOE_EXPERT_EFFICIENCY_EP = MOE_EXPERT_EFFICIENCY
# Pipeline parallelism: stages run one after the other for one sequence (no
# bandwidth gain), plus the bubble. Calibrated: PP4 on A100 (gemma-3-12b)
# measured 0.75 of the one-stage time.
PP_OVERHEAD        = {1: 1.00, 2: 0.85, 4: 0.75, 8: 0.65}

# Dense BF16 tensor TFLOPS per GPU (NVIDIA datasheets, without sparsity; the
# RTX PRO Blackwell figures are derived from the published FP4 TOPS and are
# approximate). Decode compute: 2 x active parameters per token.
GPU_DENSE_BF16_TFLOPS = {
    "T4": 65, "A10G": 70, "L4": 121, "L40S": 362, "RTX PRO 4500": 200, "RTX PRO 6000": 500,
    "A100 40GB": 312, "A100 80GB": 312, "H100 80GB": 989, "H200 141GB": 989,
    "B200 180GB": 2250, "B300 288GB": 2250,
}
# Share of peak a decode step's compute reaches; it binds when a step carries
# many tokens (a large batch, or the drafted tokens of speculative decoding).
# Fitted on the four speculative runs (Ergo + DSpark on H200 and B300,
# gpt-oss-120b + Eagle3 on H100, Llama-3.3-70B + Eagle3 on 8 x H100), with
# each draft's measured acceptance: 15.9% rms, worst 30%.
DECODE_MFU = 0.30
DECODE_MFU_MOE = 0.10        # an MoE's grouped expert GEMMs
# How far a speed estimate can be off for a model that was not measured
# (leave-one-out over the benchmarked models); new-model says so.
SPEED_UNCERTAINTY = 0.35
PREFILL_MFU = 0.5            # prefill is one large GEMM per layer: closer to peak


def max_num_seqs(inst: Instance) -> int:
    """vLLM's default limit of sequences one engine runs at once (v0.33,
    engine/arg_utils.py): 1024 on GPUs of 70 GiB or more other than A100,
    else 256. More users wait in its queue."""
    return 1024 if inst.vram_gb >= 70 and "A100" not in inst.gpu else 256


@dataclass(frozen=True)
class StepProfile:
    """The cost of one decode step of one engine (seconds). per_user_tok_s
    evaluates it at a number of running sequences."""
    weights_s:         float     # weights every step reads (an MoE: what is not an expert)
    experts_s:         float     # an MoE: all routed experts (0 for a dense model)
    active_ratio:      float     # an MoE: experts per token / experts
    kv_s_per_seq:      float     # one sequence's KV cache at `context` tokens
    compute_s_per_seq: float     # decode GEMMs of one sequence
    comm_s:            float     # all-reduce (and all-to-all) per step
    pp_factor:         float
    dp:                int       # data-parallel engines the users spread over
    max_seqs:          int       # vLLM's running-sequence limit per engine
    context:           int
    prefill_s:         float = 0.0   # one request's prompt (input_tokens), 0: not counted
    input_tokens:      int = 0
    output_tokens:     int = 0
    # Speculative decoding: tokens a draft proposes per step (0: none), and the
    # tokens a step then yields on average (1 + those accepted).
    spec_tokens:       int = 0
    spec_yield:        float = 1.0
    # The draft model's own work per step: its weights read once per draft
    # pass (with_speculative); and the engine's time to read one byte of BF16
    # weights, which a draft model's are.
    draft_s:           float = 0.0
    bf16_s_per_byte:   float = 0.0


def _bytes_per_param(model: ModelSpec, weight_q: str) -> float:
    return weight_bytes(model, weight_q) / model.params if model.params else WEIGHT_BYTES[weight_q]


def _active_params(model: ModelSpec) -> float:
    if model.active_params:
        return float(model.active_params)
    if model.is_moe and model.num_experts > 0 and model.active_experts > 0:
        # A config without expert sizes: ~85 % of an MoE's weights are experts.
        return model.params * (0.15 + 0.85 * model.active_experts / model.num_experts)
    return float(model.params)


def step_profile(inst: Instance, model: ModelSpec, weight_q: str, kv_q: str = "fp16", *, tp: int = 1,
                 pp: int = 1, dp: int = 1, context: int = 1024, expert_parallel: bool = False,
                 shared_mode: bool = False, input_tokens: int = 0, output_tokens: int = 0,
                 nodes: int = 1) -> StepProfile:
    """`nodes` > 1: the tensor-parallel group spans that many nodes (its
    all-reduces cross EFA); 1: it stays inside one node."""
    from .vram import kv_bytes
    bw = inst.hbm_bandwidth_tb_s * 1e12 * max(1, tp)
    if shared_mode:
        bw /= TIME_SLICE_REPLICAS
    eff = DECODE_KERNEL_EFFICIENCY_BY_DTYPE.get(weight_q, DECODE_KERNEL_EFFICIENCY)
    if _quant_compat_warning(inst, weight_q, kv_q) is not None:
        eff *= 0.5                                   # software kernels for an unsupported dtype
    elif inst.gpu.startswith(RTX_PRO_GPUS) and weight_q in RTX_PRO_SLOW_DTYPES:
        eff *= RTX_PRO_SLOW_FACTOR
    per_param = _bytes_per_param(model, weight_q)
    moe = model.is_moe and model.num_experts > 0 and model.active_experts > 0
    if moe:
        experts = model.expert_params or model.params * 0.85
        ratio = model.active_experts / model.num_experts
    else:
        experts, ratio = 0.0, 0.0
    flops = (GPU_DENSE_BF16_TFLOPS.get(inst.gpu, 100) * 1e12 * max(1, tp)
             * (DECODE_MFU_MOE if moe else DECODE_MFU))
    comm = 0.0
    if tp > 1 and nodes > 1:
        comm = model.num_layers * INTER_NODE_TP_LAYER_LATENCY_S
        if moe and expert_parallel:
            comm += model.num_layers * INTER_NODE_EP_LAYER_LATENCY_S
    elif tp > 1:
        tp_lat = (TP_LAYER_LATENCY_BY_ARCH.get(inst.arch_family, TP_LAYER_LATENCY_S[True]) if inst.has_nvlink
                  else TP_LAYER_LATENCY_S[False])
        comm = model.num_layers * tp_lat
        if moe and expert_parallel:
            comm += model.num_layers * EP_LAYER_LATENCY_BY_ARCH.get(inst.arch_family, EP_LAYER_LATENCY_S)
    elif moe and dp > 1:
        # vLLM spreads an MoE's experts over every GPU of a data-parallel
        # deployment (DP x TP), with or without expert parallelism: every
        # engine steps together, and each layer gathers the engines' tokens
        # and scatters them back. With TP the all-reduces above already cost
        # that (Ergo and NemoChonk-Flash TP4 x DP2 fit without more); with TP1
        # nothing did: NemoChonk-Nano as DP8 on 8 x H200 measured 180 tok/s for
        # one user, estimated 289 as 8 independent engines (bench, 2026-12-19).
        # Taken at a tensor-parallel layer's cost: 169.
        comm = model.num_layers * (TP_LAYER_LATENCY_BY_ARCH.get(inst.arch_family, TP_LAYER_LATENCY_S[True])
                                   if inst.has_nvlink else TP_LAYER_LATENCY_S[False])
    if moe:
        comm += MOE_STEP_OVERHEAD_S
    # What every step reads besides the experts: from the active parameters when
    # known (a checkpoint can hold parts no token reads, e.g. a vision tower or a
    # draft layer), else everything that is not an expert.
    non_expert = model.params - experts
    if model.active_params:
        non_expert = max(0.0, model.active_params - experts * ratio)
    return StepProfile(
        weights_s=non_expert * per_param / (bw * eff),
        experts_s=experts * per_param / (bw * eff * (MOE_EXPERT_EFFICIENCY_EP if expert_parallel and tp > 1
                                                   else MOE_EXPERT_EFFICIENCY)),
        active_ratio=ratio,
        kv_s_per_seq=kv_bytes(model, kv_q, max(1, context)) / (bw * eff) if bw else 0.0,
        compute_s_per_seq=2 * _active_params(model) / flops,
        comm_s=comm,
        pp_factor=PP_OVERHEAD.get(pp, 0.80),
        dp=max(1, dp),
        max_seqs=max_num_seqs(inst),
        context=context,
        prefill_s=(2 * _active_params(model) * input_tokens
                   / (GPU_DENSE_BF16_TFLOPS.get(inst.gpu, 100) * 1e12 * max(1, tp) * PREFILL_MFU)
                   if input_tokens and output_tokens else 0.0),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        bf16_s_per_byte=1.0 / (bw * DECODE_KERNEL_EFFICIENCY_BY_DTYPE["bf16"]) if bw else 0.0,
    )


def step_time(p: StepProfile, seqs: int, tokens: int = 1) -> float:
    """One engine step with `seqs` sequences running, each carrying `tokens`
    (1 + the drafted tokens a step checks with speculative decoding): the
    experts and the compute grow with the tokens, the KV read with the
    sequences."""
    n = max(1, min(seqs, p.max_seqs))
    t = n * max(1, tokens)
    # Routing concentrates across sequences (a batch of them touches far fewer
    # experts than independent routing would); the drafted tokens of one
    # sequence spread like independent tokens (gpt-oss + Eagle3: checking 8
    # tokens cost ~2.5 normal steps for one user).
    # never less than one token's experts (one sequence reads its full top-k)
    b_eff = max(1.0, min(n, MOE_EFFECTIVE_BATCH_SCALE * math.sqrt(n))) * max(1, tokens)
    touched = (1.0 - (1.0 - p.active_ratio) ** b_eff) if p.experts_s else 0.0
    memory = p.weights_s + p.experts_s * touched + n * p.kv_s_per_seq
    drafting = p.draft_s if tokens > 1 else 0.0
    return max(MIN_STEP_S, max(memory, t * p.compute_s_per_seq) + p.comm_s + drafting)


def with_speculative(p: StepProfile, drafted: int, accepted: float, draft_bytes: float = 0.0,
                     passes: int | None = None) -> StepProfile:
    """The step profile of a model served with speculative decoding: each step
    checks `drafted` tokens per sequence and yields 1 + `accepted`. The draft
    model (`draft_bytes` of weights; 0: none, or inside the checkpoint) runs
    `passes` times per step first, reading its weights each time: once per
    drafted token for a draft that proposes one token per pass (EAGLE, a small
    model), once for one that proposes them all in one
    (speculative.draft_passes). gpt-oss-120b + Eagle3 on one H100: 7 passes
    over its 1.5 GiB draft are ~5 ms of a ~15 ms step; without them the step
    gave a 1.3x gain for one user, with them 0.9x, measured 1.0x."""
    from dataclasses import replace
    drafted = max(0, drafted)
    n = drafted if passes is None else max(0, passes)
    return replace(p, spec_tokens=drafted, spec_yield=1.0 + max(0.0, min(accepted, drafted)),
                   draft_s=n * max(0.0, draft_bytes) * p.bf16_s_per_byte)


def single_stream_decode_tok_s(
    inst:        Instance,
    model:       ModelSpec,
    weight_q:    str,
    total_gpus:  int,
    shared_mode: bool = False,
    kv_q:        str = "fp16",
    tp_degree:   int = 1,
    pp_degree:   int = 1,
    expert_parallel: bool = False,
) -> float:
    """Estimated single-user decode tok/s: one sequence through one engine step
    (step_profile). Decode is bound by HBM bandwidth: the step reads the active
    weights once over the tensor-parallel GPUs' bandwidth, then communicates.
    Pipeline parallelism does not add bandwidth for one sequence (its stages
    run in turn); time-slicing (shared_mode) divides the bandwidth by the
    number of tenants; a dtype without native kernels on this GPU runs at
    about half speed."""
    if inst.hbm_bandwidth_tb_s <= 0 or model.params <= 0:
        return 0.0
    p = step_profile(inst, model, weight_q, kv_q, tp=tp_degree, pp=pp_degree, context=1,
                     expert_parallel=expert_parallel, shared_mode=shared_mode)
    return p.pp_factor / step_time(p, 1)


# The step model's: a batch of B sequences touches experts like
# min(B, 0.5 * sqrt(B)) independent tokens, jointly fitted with the MoE terms
# above (gpt-oss-120b: 64 users read ~a fifth of what independent routing
# would; reading more would exceed the H100's memory bandwidth at the measured
# speed).
MOE_EFFECTIVE_BATCH_SCALE = 0.5


def per_user_tok_s(single_stream: float, concurrency: int, step: StepProfile | None = None) -> float:
    """Per-user decode tok/s with `concurrency` users: they spread over the
    step's data-parallel engines, and each engine's step (step_time) grows with
    the KV its sequences read, the experts they touch and, at large batches,
    compute; above vLLM's running-sequence limit the rest wait. Without a step
    (no model to profile) the single-stream figure is all there is."""
    if step is None:
        return single_stream
    per_engine = math.ceil(max(1, concurrency) / step.dp)
    running = min(per_engine, step.max_seqs)
    speed = step.pp_factor * step.spec_yield / step_time(step, running, 1 + step.spec_tokens)
    if step.prefill_s and step.output_tokens:
        # Prompts take their share of the engine: while one answer streams,
        # each of the engine's other users sends a prompt once, and its
        # prefill pauses the running answers. (A user's own prompt comes
        # before its answer starts: the time to the first token, not the
        # speed.) Ergo + DSpark on 8 x H200 with 8.6k-token prompts measured
        # 35 / 11 tok/s each at 16 / 64 users; this gives 36 / 11 (until
        # 2026-12-09 the pauses of all users were set against one answer
        # without them: 4 / 1).
        answer = step.output_tokens / speed
        speed *= answer / (answer + (per_engine - 1) * step.prefill_s)
    return speed * running / per_engine           # the queued ones get a share of the time
