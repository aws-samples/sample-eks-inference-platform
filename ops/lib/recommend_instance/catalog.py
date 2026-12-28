"""Instance catalog, VRAM/KV byte tables, cluster constants, and quant-vs-hardware
compatibility checks."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass


# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #

HF_API = "https://huggingface.co/api/models/{}"
HF_RAW_CONFIG = "https://huggingface.co/{}/resolve/main/config.json"
HF_RAW_TOKENIZER_CONFIG = "https://huggingface.co/{}/resolve/main/tokenizer_config.json"
HF_RAW_FILE = "https://huggingface.co/{}/resolve/main/{}"

# Bytes per element for weights, by quantisation label.
WEIGHT_BYTES = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "fp8":  1.0,
    "int4": 0.5,
    "gptq4": 0.5,
    "awq4":  0.5,
    "nf4":   0.5,
    # Microscaling FP4 (OCP MX spec) — the native distribution format of
    # frontier open-weight checkpoints like gpt-oss and Kimi-K3. 4-bit
    # elements + per-32-element FP8 scale ⇒ ~0.56 B/param effective; we keep
    # 0.5 for consistency with the other 4-bit labels (the 15% overhead pad
    # in estimate_vram absorbs the scale factors).
    "mxfp4": 0.5,
    # NVIDIA's FP4: 4-bit elements + an FP8 scale per 16 (+ one per tensor).
    "nvfp4": 0.5,
}

# Bytes per element for KV cache.
KV_BYTES = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8":  1.0,
    "int8": 1.0,
}

# Cluster Karpenter NodePool constraints (from terraform/30.eks/30.cluster/karpenter/).
# Both NodePools now accept any NVIDIA-backed G or P instance. `gpu-shared`
# additionally requires a single GPU per node (time-slicing precondition).
CLUSTER_INFERENCE_CATEGORIES = {"g", "p"}
CLUSTER_SHARED_CATEGORIES    = {"g"}
CLUSTER_GPU_MANUFACTURER     = "nvidia"
# What the NodePools refuse on top of that: the `instance-family NotIn [...]`
# list and the `instance-generation Gte N` floor of each file. The floor is on
# the number in the family name, so it also refuses p4d/p4de (generation 4).
# nodepool_refusal() below is the only reader; tests/test_catalog_g7.py compares
# these values with the two YAML files, so they cannot drift apart unnoticed.
CLUSTER_EXCLUDED_FAMILIES = {
    "gpu-inference": frozenset({"g4dn", "g4ad", "p3", "p3dn", "p2"}),
    "gpu-shared":    frozenset({"g4dn", "g4ad"}),
}
# The largest GPU families have a NodePool of their own, gpu-large
# (karpenter/large-gpu.yaml: local NVMe as scratch). gpu-inference's rendered
# exclusion list adds them; both pools label their nodes workload-type
# gpu-inference, so a dedicated model reaches either. karpenter.tf,
# gpu_large_family_list, holds the same list.
CLUSTER_LARGE_FAMILIES = frozenset({"p5", "p5e", "p5en", "p6-b200", "p6-b300"})
# Families the NodePools add to that list on older Kubernetes versions: g7 needs
# NVIDIA driver 595, which the Bottlerocket NVIDIA AMIs ship for Kubernetes 1.37
# and later only (karpenter.tf, gpu_needs_driver_595). The cluster's version comes
# from KUBERNETES_VERSION_ENV, which platformctl sets from the environment's
# tfvars; when it is not known, these families are offered.
MIN_KUBERNETES_FOR_FAMILY = {"g7": (1, 37)}
KUBERNETES_VERSION_ENV = "PLATFORM_KUBERNETES_VERSION"


def cluster_kubernetes_version() -> tuple[int, int] | None:
    """(major, minor) of the target cluster's Kubernetes, or None when unknown."""
    m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", os.environ.get(KUBERNETES_VERSION_ENV, ""))
    return (int(m.group(1)), int(m.group(2))) if m else None
CLUSTER_MIN_INSTANCE_GENERATION = {"gpu-inference": 5, "gpu-shared": 5}
# Matches the `replicas: 4` in terraform/30.eks/30.cluster/karpenter/gpu-shared.yaml
# under kubelet-device-plugins.nvidia.time-slicing. When gpu-shared is used,
# NVIDIA advertises 1 physical GPU as this many logical slots. Time-slicing
# does NOT partition GPU memory — all co-located models compete for the full
# VRAM, so a model is shared-eligible only if TIME_SLICE_REPLICAS copies of it
# fit in the GPU's memory.
TIME_SLICE_REPLICAS = 4
# Fallback pricing region — matches the static catalog. Overridden when the
# Pricing API is reachable or a cached snapshot exists for the target region.
CATALOG_PRICING_REGION = "us-east-1"
PRICING_CACHE_TTL_SEC  = 30 * 24 * 3600  # 30 days

# Valid GPU counts for vLLM tensor parallelism.
TP_DEGREES = (1, 2, 4, 8)


# --------------------------------------------------------------------------- #
# Instance catalog                                                            #
#                                                                             #
# Prices are approximate us-east-1 on-demand ($/hr) and are used only when the #
# AWS Pricing API cannot be reached. With boto3 available, per-region prices   #
# are fetched at runtime and cached to ~/.cache/ai-platform/pricing-*.json.    #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Instance:
    name:                str
    gpu:                 str
    num_gpus:            int
    # GPU memory per GPU in GiB, as EC2 reports it (DescribeInstanceTypes,
    # GpuInfo MemoryInfo SizeInMiB, rounded down): what the fit, the context
    # and the minVramPerGpuGiB floor (Karpenter's instance-gpu-memory) work
    # from. A10G and L4 report 22,888 MiB and L40S 45,776 MiB, not the 24 and
    # 48 GB they are sold as (summary_parts.gpu_label shows those); until
    # 2026-12-09 they were 24 and 48 here, so a model sized to fill one could
    # not be scheduled and its context was overstated.
    vram_gb:             int
    vcpu:                int
    mem_gb:              int     # host RAM
    price_usd_h:         float   # us-east-1 on-demand, approximate fallback
    gpu_manufacturer:    str   = "nvidia"
    has_nvlink:          bool  = False  # NVLink interconnect (affects TP vs PP choice)
    hbm_bandwidth_tb_s:  float = 0.0    # per-GPU HBM bandwidth (TB/s) — drives decode tok/s
    compute_capability:  str   = ""     # NVIDIA CUDA compute capability ("7.5", "8.0", ...)
    arch_family:         str   = ""     # "Turing" | "Ampere" | "Ada" | "Hopper" | "Blackwell"
    # True for instance types that are practically procured via EC2 Capacity
    # Blocks (frontier accelerators with little/no on-demand pool). Surfaces a
    # note in the recommendation; requires gpu_capacity_reservation_ids in
    # tfvars so the gpu-inference NodePool can target the reservation.
    needs_capacity_block: bool = False

    @property
    def family(self) -> str:
        return self.name.split(".", 1)[0]

    @property
    def size(self) -> str:
        return self.name.split(".", 1)[1]

    @property
    def category(self) -> str:
        """G or P (first letter of the family)."""
        return self.family[0]

    @property
    def generation(self) -> int:
        """The number in the family name (g6e -> 6, p4de -> 4, p6-b300 -> 6) —
        what Karpenter puts in the instance-generation label."""
        m = re.match(r"[a-z]+(\d+)", self.family)
        return int(m.group(1)) if m else 0

    @property
    def total_vram_gb(self) -> int:
        return self.vram_gb * self.num_gpus


# HBM bandwidth values are per-GPU, taken from NVIDIA datasheets:
#   T4   320 GB/s   (Turing,  cc 7.5,  fp16 tensor cores only — no native bf16/fp8/int4-Marlin)
#   L4   300 GB/s   (Ada,     cc 8.9,  bf16 + fp8 + int4 OK)
#   A10G 600 GB/s   (Ampere,  cc 8.6,  bf16 + int4 OK; no fp8)
#   L40S 864 GB/s   (Ada,     cc 8.9,  bf16 + fp8 + int4 OK)
#   A100-40 1555 GB/s (Ampere, cc 8.0, bf16 + int4 OK; no fp8)
#   A100-80 2039 GB/s (Ampere, cc 8.0, bf16 + int4 OK; no fp8)
#   H100  3350 GB/s (Hopper,  cc 9.0,  fp8 + bf16 + int4 OK)
#   H200  4800 GB/s (Hopper,  cc 9.0,  fp8 + bf16 + int4 OK)
#   B300  8000 GB/s (Blackwell Ultra, cc 10.0, native fp4/mxfp4 + fp8 + bf16)
#   RTX PRO 4500 Server  800 GB/s GDDR7 (Blackwell, cc 12.0, fp4 + fp8 + bf16)
#   RTX PRO 6000 Server 1597 GB/s GDDR7 (Blackwell, cc 12.0, fp4 + fp8 + bf16)
INSTANCES: list[Instance] = [
    # g4dn — T4 (no NVLink, Turing — limited dtype support)
    Instance("g4dn.xlarge",   "T4",         1, 16,   4,  16,  0.526,
             hbm_bandwidth_tb_s=0.32, compute_capability="7.5", arch_family="Turing"),
    Instance("g4dn.2xlarge",  "T4",         1, 16,   8,  32,  0.752,
             hbm_bandwidth_tb_s=0.32, compute_capability="7.5", arch_family="Turing"),
    Instance("g4dn.12xlarge", "T4",         4, 16,  48, 192,  3.912,
             hbm_bandwidth_tb_s=0.32, compute_capability="7.5", arch_family="Turing"),

    # g5 — A10G, 24 GB (22,888 MiB) (no NVLink, Ampere)
    Instance("g5.xlarge",     "A10G",       1, 22,   4,  16,  1.006,
             hbm_bandwidth_tb_s=0.60, compute_capability="8.6", arch_family="Ampere"),
    Instance("g5.2xlarge",    "A10G",       1, 22,   8,  32,  1.212,
             hbm_bandwidth_tb_s=0.60, compute_capability="8.6", arch_family="Ampere"),
    Instance("g5.4xlarge",    "A10G",       1, 22,  16,  64,  1.624,
             hbm_bandwidth_tb_s=0.60, compute_capability="8.6", arch_family="Ampere"),
    Instance("g5.12xlarge",   "A10G",       4, 22,  48, 192,  5.672,
             hbm_bandwidth_tb_s=0.60, compute_capability="8.6", arch_family="Ampere"),
    Instance("g5.48xlarge",   "A10G",       8, 22, 192, 768, 16.288,
             hbm_bandwidth_tb_s=0.60, compute_capability="8.6", arch_family="Ampere"),

    # g6 — L4, 24 GB (22,888 MiB) (no NVLink, Ada — supports fp8)
    Instance("g6.xlarge",     "L4",         1, 22,   4,  16,  0.805,
             hbm_bandwidth_tb_s=0.30, compute_capability="8.9", arch_family="Ada"),
    Instance("g6.2xlarge",    "L4",         1, 22,   8,  32,  0.978,
             hbm_bandwidth_tb_s=0.30, compute_capability="8.9", arch_family="Ada"),
    Instance("g6.4xlarge",    "L4",         1, 22,  16,  64,  1.323,
             hbm_bandwidth_tb_s=0.30, compute_capability="8.9", arch_family="Ada"),
    # g6.8xlarge: the cheapest GPU type with EFA (EC2 DescribeInstanceTypes,
    # 2026-12-03: 1x L4, 32 vCPU, 128 GiB, 1 EFA interface; $2.0144/h in
    # us-east-1). Used for multi-node serving of small models (the E2E).
    Instance("g6.8xlarge",    "L4",         1, 22,  32, 128,  2.0144,
             hbm_bandwidth_tb_s=0.30, compute_capability="8.9", arch_family="Ada"),
    Instance("g6.12xlarge",   "L4",         4, 22,  48, 192,  4.602,
             hbm_bandwidth_tb_s=0.30, compute_capability="8.9", arch_family="Ada"),
    Instance("g6.48xlarge",   "L4",         8, 22, 192, 768, 13.350,
             hbm_bandwidth_tb_s=0.30, compute_capability="8.9", arch_family="Ada"),

    # g6e — L40S, 48 GB (45,776 MiB) (no NVLink, Ada — supports fp8; prefer PP over TP for multi-GPU)
    Instance("g6e.xlarge",    "L40S",       1, 44,   4,  32,  1.861,
             hbm_bandwidth_tb_s=0.86, compute_capability="8.9", arch_family="Ada"),
    Instance("g6e.2xlarge",   "L40S",       1, 44,   8,  64,  2.242,
             hbm_bandwidth_tb_s=0.86, compute_capability="8.9", arch_family="Ada"),
    Instance("g6e.4xlarge",   "L40S",       1, 44,  16, 128,  3.004,
             hbm_bandwidth_tb_s=0.86, compute_capability="8.9", arch_family="Ada"),
    # g6e.8xlarge: the cheapest L40S type with EFA (EC2 DescribeInstanceTypes
    # and the Price List, us-east-1, 2026-12-03).
    Instance("g6e.8xlarge",   "L40S",       1, 44,  32, 256,  4.52856,
             hbm_bandwidth_tb_s=0.86, compute_capability="8.9", arch_family="Ada"),
    Instance("g6e.12xlarge",  "L40S",       4, 44,  48, 384, 10.493,
             hbm_bandwidth_tb_s=0.86, compute_capability="8.9", arch_family="Ada"),
    Instance("g6e.48xlarge",  "L40S",       8, 44, 192, 1536, 30.131,
             hbm_bandwidth_tb_s=0.86, compute_capability="8.9", arch_family="Ada"),

    # g7 — RTX PRO 4500 Blackwell Server Edition, 32 GB GDDR7 (no NVLink;
    # PCIe). Sizes and memory from EC2 DescribeInstanceTypes (32768 MiB/GPU),
    # prices from the AWS Price List (us-east-1, 2026-11-26).
    Instance("g7.2xlarge",    "RTX PRO 4500", 1, 32,   8,  32,  2.520,
             hbm_bandwidth_tb_s=0.80, compute_capability="12.0", arch_family="Blackwell"),
    Instance("g7.4xlarge",    "RTX PRO 4500", 1, 32,  16,  64,  3.042,
             hbm_bandwidth_tb_s=0.80, compute_capability="12.0", arch_family="Blackwell"),
    Instance("g7.8xlarge",    "RTX PRO 4500", 1, 32,  32, 128,  4.086,
             hbm_bandwidth_tb_s=0.80, compute_capability="12.0", arch_family="Blackwell"),
    Instance("g7.12xlarge",   "RTX PRO 4500", 2, 32,  48, 192,  7.128,
             hbm_bandwidth_tb_s=0.80, compute_capability="12.0", arch_family="Blackwell"),
    Instance("g7.24xlarge",   "RTX PRO 4500", 4, 32,  96, 384, 14.257,
             hbm_bandwidth_tb_s=0.80, compute_capability="12.0", arch_family="Blackwell"),
    Instance("g7.48xlarge",   "RTX PRO 4500", 8, 32, 192, 768, 28.513,
             hbm_bandwidth_tb_s=0.80, compute_capability="12.0", arch_family="Blackwell"),

    # g7e — RTX PRO 6000 Blackwell Server Edition, 96 GB GDDR7 (no NVLink;
    # GPUDirect P2P over PCIe). EC2: 98304 MiB/GPU.
    Instance("g7e.2xlarge",   "RTX PRO 6000", 1, 96,   8,   64,  3.363,
             hbm_bandwidth_tb_s=1.60, compute_capability="12.0", arch_family="Blackwell"),
    Instance("g7e.4xlarge",   "RTX PRO 6000", 1, 96,  16,  128,  3.998,
             hbm_bandwidth_tb_s=1.60, compute_capability="12.0", arch_family="Blackwell"),
    Instance("g7e.8xlarge",   "RTX PRO 6000", 1, 96,  32,  256,  5.268,
             hbm_bandwidth_tb_s=1.60, compute_capability="12.0", arch_family="Blackwell"),
    Instance("g7e.12xlarge",  "RTX PRO 6000", 2, 96,  48,  512,  8.286,
             hbm_bandwidth_tb_s=1.60, compute_capability="12.0", arch_family="Blackwell"),
    Instance("g7e.24xlarge",  "RTX PRO 6000", 4, 96,  96, 1024, 16.572,
             hbm_bandwidth_tb_s=1.60, compute_capability="12.0", arch_family="Blackwell"),
    Instance("g7e.48xlarge",  "RTX PRO 6000", 8, 96, 192, 2048, 33.144,
             hbm_bandwidth_tb_s=1.60, compute_capability="12.0", arch_family="Blackwell"),

    # p4d / p4de — A100 (NVLink, Ampere)
    Instance("p4d.24xlarge",  "A100 40GB",  8, 40,  96, 1152, 32.773, has_nvlink=True,
             hbm_bandwidth_tb_s=1.555, compute_capability="8.0", arch_family="Ampere"),
    Instance("p4de.24xlarge", "A100 80GB",  8, 80,  96, 1152, 40.966, has_nvlink=True,
             hbm_bandwidth_tb_s=2.039, compute_capability="8.0", arch_family="Ampere"),

    # p5 / p5e / p5en — H100 / H200 (NVLink, Hopper — supports fp8)
    # 2026-12-06: 1x H100 80GB, 16 vCPU, 256 GiB, $6.88/h On-Demand (us-west-2).
    # Offered in every us-west-2 zone; the cheapest way to one H100.
    Instance("p5.4xlarge",    "H100 80GB",  1, 80, 16, 256, 6.880,
             hbm_bandwidth_tb_s=3.35, compute_capability="9.0", arch_family="Hopper"),
    Instance("p5.48xlarge",   "H100 80GB",  8, 80, 192, 2048, 98.320, has_nvlink=True,
             hbm_bandwidth_tb_s=3.35, compute_capability="9.0", arch_family="Hopper"),
    Instance("p5e.48xlarge",  "H200 141GB", 8, 141, 192, 2048, 118.020, has_nvlink=True,
             hbm_bandwidth_tb_s=4.80, compute_capability="9.0", arch_family="Hopper"),
    Instance("p5en.48xlarge", "H200 141GB", 8, 141, 192, 2048, 124.000, has_nvlink=True,
             hbm_bandwidth_tb_s=4.80, compute_capability="9.0", arch_family="Hopper"),

    # p6-b200 — B200 Blackwell (NVLink; native fp4/mxfp4 tensor cores). From EC2
    # DescribeInstanceTypes (us-east-1, 2026-12-03): 8x B200 at 183,359 MiB
    # (179 GiB, the binary figure as for p6-b300), 2 TiB host memory, 192 vCPU;
    # on-demand $113.93/h in us-east-1. Usually procured via Capacity Blocks.
    Instance("p6-b200.48xlarge", "B200 180GB", 8, 179, 192, 2048, 113.9328,
             has_nvlink=True, hbm_bandwidth_tb_s=8.00, compute_capability="10.0",
             arch_family="Blackwell", needs_capacity_block=True),

    # p6-b300 — B300 Blackwell Ultra (NVLink; native fp4/mxfp4 tensor cores).
    # EC2 reports 275,040 MiB/GPU (= 288 GB marketing ≈ 268 GiB); vram_gb uses
    # the binary figure because estimate_vram computes needs in GiB (1024³).
    # 2.1 TiB aggregate — the single-node home for trillion-param-class MoE
    # checkpoints (e.g. Kimi-K3 at mxfp4). Practically procured via EC2
    # Capacity Blocks: set gpu_capacity_reservation_ids in tfvars so the
    # gpu-reserved NodePool can target the reservation.
    Instance("p6-b300.48xlarge", "B300 288GB", 8, 268, 192, 4096, 142.416,
             has_nvlink=True, hbm_bandwidth_tb_s=8.00, compute_capability="10.0",
             arch_family="Blackwell", needs_capacity_block=True),
]


# EFA interfaces per instance type (EC2 DescribeInstanceTypes,
# NetworkInfo.EfaInfo.MaximumEfaInterfaces, 2026-12-03). A type missing here
# has no EFA. A MultiNodeEndpoint requests this many per node (efaPerNode).
EFA_INTERFACES = {
    "g4dn.12xlarge": 1, "g5.12xlarge": 1, "g5.48xlarge": 1,
    "g6.8xlarge": 1, "g6.12xlarge": 1, "g6.48xlarge": 1,
    "g6e.8xlarge": 1, "g6e.12xlarge": 1, "g6e.48xlarge": 4,
    "g7.8xlarge": 1, "g7.12xlarge": 1, "g7.24xlarge": 1, "g7.48xlarge": 2,
    "g7e.8xlarge": 1, "g7e.12xlarge": 1, "g7e.24xlarge": 2, "g7e.48xlarge": 4,
    "p4d.24xlarge": 4, "p4de.24xlarge": 4,
    "p5.48xlarge": 32, "p5e.48xlarge": 32, "p5en.48xlarge": 16,
    "p6-b200.48xlarge": 8, "p6-b300.48xlarge": 16,
}


# The instance types the region in use offers (EC2 DescribeInstanceTypeOfferings),
# set once per run by the CLI; None = unknown, nothing is left out. Every
# candidate search consults region_offers().
_REGION_OFFERINGS: frozenset[str] | None = None


def set_region_offerings(names: frozenset[str] | None) -> None:
    global _REGION_OFFERINGS
    _REGION_OFFERINGS = frozenset(names) if names is not None else None


def region_offers(inst: Instance) -> bool:
    """False only when the region's list is known and lacks `inst`."""
    return _REGION_OFFERINGS is None or inst.name in _REGION_OFFERINGS


def efa_interfaces(inst: Instance) -> int:
    return EFA_INTERFACES.get(inst.name, 0)


# Instance types whose EFA bandwidth can carry tensor parallelism across nodes
# (an all-reduce on every layer crosses the network): 3,200 Gbps per node or
# more (EC2 accelerated computing specs: p5, p5e, p5en, p6-b200 3,200 Gbps;
# p6-b300 6,400 Gbps). The others (100-400 Gbps) keep tensor parallel inside a
# node and pipeline parallel across nodes, where only the activations between
# stages cross the network.
TP_ACROSS_NODES_TYPES = frozenset({"p5.48xlarge", "p5e.48xlarge", "p5en.48xlarge",
                                   "p6-b200.48xlarge", "p6-b300.48xlarge"})


def dedicated_nodepool(inst: Instance) -> str:
    """The NodePool that launches `inst` for a model with GPUs of its own."""
    return "gpu-large" if inst.family in CLUSTER_LARGE_FAMILIES else "gpu-inference"


def nodepool_refusal(inst: Instance, nodepool: str) -> str | None:
    """Why the `nodepool` NodePool ("gpu-inference" or "gpu-shared") can never
    launch `inst`: the requirement it fails, worded for a message. None when the
    NodePool admits it.

    The one place that mirrors the instance-type `requirements` of
    terraform/30.eks/30.cluster/karpenter/gpu-{inference,shared}.yaml."""
    shared = nodepool == "gpu-shared"
    categories = CLUSTER_SHARED_CATEGORIES if shared else CLUSTER_INFERENCE_CATEGORIES
    if inst.gpu_manufacturer != CLUSTER_GPU_MANUFACTURER:
        return f"instance-gpu-manufacturer In [{CLUSTER_GPU_MANUFACTURER}]"
    if inst.category not in categories:
        return f"instance-category In [{', '.join(sorted(categories))}]"
    excluded = CLUSTER_EXCLUDED_FAMILIES[nodepool]
    if inst.family in excluded:
        return f"instance-family NotIn [{', '.join(sorted(excluded))}]"
    needs = MIN_KUBERNETES_FOR_FAMILY.get(inst.family)
    running = cluster_kubernetes_version()
    if needs and running and running < needs:
        return (f"instance-family NotIn [{', '.join(sorted(excluded | {inst.family}))}] on Kubernetes "
                f"{running[0]}.{running[1]}: {inst.family} needs NVIDIA driver 595, which the Bottlerocket "
                f"AMIs ship for Kubernetes {needs[0]}.{needs[1]} and later")
    floor = CLUSTER_MIN_INSTANCE_GENERATION[nodepool]
    if inst.generation < floor:
        return f"instance-generation Gte {floor} ({inst.family} is generation {inst.generation})"
    if shared and inst.num_gpus != 1:
        return "instance-gpu-count In [1]"
    return None


# --------------------------------------------------------------------------- #
# Quant ↔ Hardware compatibility (PR 4)                                       #
# --------------------------------------------------------------------------- #

# Min compute capability required for native tensor-core support of each dtype.
# Lower compute capability falls back to slow software emulation, often defeating
# the purpose of the optimization.
QUANT_MIN_COMPUTE_CAPABILITY = {
    "fp32":  "7.5",   # universal
    "fp16":  "7.0",   # Volta+
    "bf16":  "8.0",   # Ampere+ (T4/Turing has no native bf16 tensor cores)
    "int8":  "7.5",   # Turing+ via DP4A
    "fp8":   "8.9",   # Ada+ (L4, L40S, H100, H200, B200)
    "int4":  "8.0",   # Ampere+ for Marlin/AWQ/GPTQ kernels
    "gptq4": "8.0",   # same as int4
    "awq4":  "8.0",   # same as int4
    "nf4":   "8.0",   # bitsandbytes 4-bit
    # MXFP4 runs on Ampere/Hopper via Marlin-style dequant kernels (vLLM's
    # gpt_oss_mxfp4 path requires cc >= 8.0); Blackwell (cc 10.0) executes it
    # natively on FP4 tensor cores.
    "mxfp4": "8.0",
    # NVFP4: native on Blackwell; elsewhere vLLM runs it weight-only through
    # Marlin (cc >= 8.0), like MXFP4.
    "nvfp4": "8.0",
}

# Same table for KV cache dtypes.
KV_QUANT_MIN_COMPUTE_CAPABILITY = {
    "fp16":  "7.0",
    "bf16":  "8.0",
    "fp8":   "8.9",
    "int8":  "7.5",
}


def _cc_lt(a: str, b: str) -> bool:
    """Compare two compute capability strings (e.g. '8.0' < '8.9')."""
    if not a or not b:
        return False
    try:
        return tuple(int(x) for x in a.split(".")) < tuple(int(x) for x in b.split("."))
    except ValueError:
        return False


def _quant_compat_warning(inst: Instance, weight_q: str, kv_q: str) -> str | None:
    """Return a human-readable warning if the requested quants don't match the GPU.

    Returns None when the combination is fully supported.
    """
    issues: list[str] = []

    min_cc_w = QUANT_MIN_COMPUTE_CAPABILITY.get(weight_q)
    if min_cc_w and inst.compute_capability and _cc_lt(inst.compute_capability, min_cc_w):
        issues.append(
            f"weights {weight_q} needs cc≥{min_cc_w}, "
            f"{inst.gpu} is cc{inst.compute_capability} ({inst.arch_family}) — "
            f"falls back to software emulation"
        )

    min_cc_k = KV_QUANT_MIN_COMPUTE_CAPABILITY.get(kv_q)
    if min_cc_k and inst.compute_capability and _cc_lt(inst.compute_capability, min_cc_k):
        issues.append(
            f"KV cache {kv_q} needs cc≥{min_cc_k}, "
            f"{inst.gpu} is cc{inst.compute_capability}"
        )

    return "; ".join(issues) if issues else None
