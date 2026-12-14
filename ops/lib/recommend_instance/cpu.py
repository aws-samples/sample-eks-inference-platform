"""CPU for a model's vLLM container (`workerCpu`).

The serving kinds cap the container's CPU at workerCpu (requests = limits).
vLLM on several GPUs keeps these processes busy at once: one worker per GPU
(on one GPU the engine runs the model itself), one engine core per
data-parallel rank, and the front end. A process that waits for its GPU
spins, so each wants a core; under the cap they are throttled instead, which
shows as slow decoding, not as an error. Measured on Ergo (8 H200s, 11 busy
processes; 2026-12-06): 4 cores, 30 tok/s for one user; 8 cores, 56.6; 32
cores, 56, of which it used 19-20 cores spinning. A process needs most of a
core, not two: what it is given beyond that it spends waiting for its GPU.
"""
from __future__ import annotations

import math

# Cores per busy process. Ergo served at full speed with 0.73 (8 cores for 11
# processes) and at half speed with 0.36 (4 cores); 1 leaves a margin over
# the first and does not hand idle cores to spinning on a shared node.
CORES_PER_BUSY_PROCESS = 1
CPU_STEP = 4
# Each kind's default workerCpu (platform/config/kro/*.yaml; a test compares).
KIND_DEFAULT_CPU = {"VLLMEndpoint": 4, "LLMDEndpoint": 8, "LLMDDisaggEndpoint": 8, "MultiNodeEndpoint": 16}


def busy_processes(gpus: int, dp: int = 1) -> int:
    """vLLM's busy processes on `gpus` GPUs with `dp` data-parallel ranks."""
    return (gpus if gpus > 1 else 0) + max(1, dp) + 1


def pod_cpu_cap(vcpu: int) -> int:
    """Cores a node of `vcpu` vCPUs can give one pod: the rest is for the
    kubelet, the system and the GPU node's daemons (device plugin, DCGM, CNI)."""
    return vcpu - max(2, vcpu // 16)


def wanted_cpu(gpus: int, dp: int = 1) -> int:
    """Cores the model's processes want, a multiple of CPU_STEP."""
    return math.ceil(CORES_PER_BUSY_PROCESS * busy_processes(gpus, dp) / CPU_STEP) * CPU_STEP


# Cores for a pod that has its whole node and streams 100 GiB or more of
# weights from the S3 cache: the streamer's reads (16 clients per GPU process,
# cache.STREAMER_CLIENTS) went ~27% faster with these (Ergo, 2026-12-06). The
# node is the pod's alone, so the cores cost nothing extra.
STREAMER_CPU = 64


def worker_cpu(kind: str, gpus: int, dp: int = 1, vcpu: int | None = None, *,
               streams_large: bool = False, whole_node: bool = True) -> int | None:
    """workerCpu to write for a pod of `gpus` GPUs on a node of `vcpu` vCPUs,
    or None when the kind's default is enough (nothing is written, so a model
    that needs no more keeps the manifest it had). `streams_large`: the pod
    streams a large model from the cache, which on a whole node gets
    STREAMER_CPU."""
    want = wanted_cpu(gpus, dp)
    if streams_large and whole_node:
        want = max(want, STREAMER_CPU)
    if vcpu:
        want = min(want, pod_cpu_cap(vcpu))
    return want if want > KIND_DEFAULT_CPU.get(kind, 0) else None


def explain(gpus: int, dp: int = 1) -> str:
    """The manifest comment: what the cores are for."""
    parts = [f"{gpus} GPU workers"] if gpus > 1 else []
    parts.append(f"{max(1, dp)} engine core{'s' if dp > 1 else ''}")
    parts.append("the front end")
    each = "a core" if CORES_PER_BUSY_PROCESS == 1 else f"{CORES_PER_BUSY_PROCESS} cores"
    return ", ".join(parts) + f": {each} each"
