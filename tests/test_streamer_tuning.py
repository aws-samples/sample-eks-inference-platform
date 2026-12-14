"""A large model streamed from the S3 cache gets the streamer settings measured fastest.

Ergo (626 GB, 8 H200s, p5e.48xlarge, us-west-2, 2026-12-06), model loading
in five alternating pairs of loads from the cache:

- vLLM's defaults (8 S3 clients and 8 MiB chunks per process, a 40 GB buffer
  for the node, 12 cores): 237, 175, 177, 179, 182 s (median 179 s, ~3.5 GB/s);
- 16 clients, 32 MiB chunks, a 128 GiB buffer, 64 cores: 317 (once), 131, 133,
  129, 126 s (median 130 s, ~4.8 GB/s), about 27% faster.

new-model writes these for a streamed model of 100 GiB or more of weights
(below that a load takes seconds, and the defaults are enough). The buffer
lives inside the pod's memory, which already holds the weights' size; the
cores go only to a pod that has its whole node.
"""
from __future__ import annotations

from recommend_instance import cache, cpu

TUNED = {
    "RUNAI_STREAMER_OBJ_CONCURRENCY": "16",
    "RUNAI_STREAMER_CHUNK_BYTESIZE": str(32 * 2**20),
    "RUNAI_STREAMER_MEMORY_LIMIT": str(128 * 2**30),
}


def env_of(lines: list[str]) -> dict[str, str]:
    out = {}
    for line in lines[1:]:
        k, v = line.split("#")[0].split(":", 1)
        out[k.strip()] = v.strip().strip('"')
    return out


def test_a_large_streamed_model_gets_the_tuned_settings():
    env = env_of(cache.extra_env_lines(583, streamed=True))
    assert {k: env[k] for k in TUNED} == TUNED
    assert env[cache.ENGINE_READY_TIMEOUT_ENV] == str(cache.ENGINE_READY_TIMEOUT_S)


def test_a_model_not_streamed_or_small_keeps_its_manifest():
    assert not set(TUNED) & set(env_of(cache.extra_env_lines(583, streamed=False)))
    assert cache.extra_env_lines(60, streamed=True) == []


def test_the_buffer_never_exceeds_the_weights_a_pod_holds():
    # a multi-node pod holds its share; the pod's memory request covers that share
    env = env_of(cache.extra_env_lines(583, streamed=True, pod_weights_gb=110))
    assert int(env["RUNAI_STREAMER_MEMORY_LIMIT"]) == 110 * 2**30


def test_the_recipe_wins_over_the_tuning():
    env = env_of(cache.extra_env_lines(583, (("RUNAI_STREAMER_OBJ_CONCURRENCY", "4"),), streamed=True))
    assert env["RUNAI_STREAMER_OBJ_CONCURRENCY"] == "4"


def test_a_whole_node_streaming_a_large_model_gets_the_cores():
    # p5e.48xlarge: 192 vCPUs, 8 GPUs, TP4 x DP2
    assert cpu.worker_cpu("VLLMEndpoint", 8, 2, 192, streams_large=True) == cpu.STREAMER_CPU
    assert cpu.worker_cpu("VLLMEndpoint", 8, 2, 192) == 12          # as before
    # a pod that shares its node does not take them
    assert cpu.worker_cpu("VLLMEndpoint", 2, 1, 192, streams_large=True, whole_node=False) is None
    # never more than the node can give
    assert cpu.worker_cpu("VLLMEndpoint", 8, 1, 48, streams_large=True) == cpu.pod_cpu_cap(48)
