"""The S3 model cache's streaming layout, and whether a model is in it.

`s3://<bucket>/weights/<org>/<model>/` holds the files of a Hugging Face repo
as they are, which is what vLLM's Run:ai Model Streamer reads. The copy is
complete only when `weights/.complete/<org>/<model>.json` exists: platformctl
cache-model writes it last, after every file is uploaded and verified.

The bucket is the cluster's (platform-config ConfigMap, key modelCacheBucket);
platformctl passes it in BUCKET_ENV. The check runs with the operator's own AWS
credentials and only reads.
"""

from __future__ import annotations

import os

BUCKET_ENV = "PLATFORM_MODEL_CACHE_BUCKET"
WEIGHTS_ROOT = "weights"
# A model this large (GiB of weights) is worth streaming; new-model says how to
# cache it when it is not.
STREAM_ADVICE_MIN_GIB = 100
# vLLM's front end waits VLLM_ENGINE_READY_TIMEOUT_S (default 600) for its
# engine processes, which load the weights first. A model this large can take
# longer, and then the container restarts and loads again, forever (Ergo,
# 626 GB, live on 2026-12-03). new-model gives it an hour.
ENGINE_READY_TIMEOUT_ENV = "VLLM_ENGINE_READY_TIMEOUT_S"
ENGINE_READY_TIMEOUT_S = 3600


# The Run:ai streamer's settings for a large streamed model, per vLLM process
# (one per GPU) except the buffer, which is the node's. Measured on Ergo (626 GB,
# 8 H200s, 2026-12-06, five alternating pairs of loads): vLLM's defaults (8
# clients, 8 MiB chunks, 40 GB) loaded in 179 s (median), these in 130 s (~27%
# faster, ~4.8 GB/s), with the cores of cpu.STREAMER_CPU. The buffer is held
# while loading, inside the pod's memory, which is at least the weights' size.
STREAMER_CLIENTS = 16
STREAMER_CHUNK_BYTES = 32 * 2**20
STREAMER_BUFFER_GIB = 128


def _int(value: str | None) -> int:
    try:
        return int(value or 0)
    except ValueError:
        return 0


def streamer_env(pod_weights_gb: float) -> list[tuple[str, str, str]]:
    """(variable, value, comment) of the streamer's settings for a pod that
    loads `pod_weights_gb` GiB of weights from the cache."""
    buffer_gib = max(1, min(STREAMER_BUFFER_GIB, int(pod_weights_gb)))
    return [
        ("RUNAI_STREAMER_OBJ_CONCURRENCY", str(STREAMER_CLIENTS), "S3 clients per GPU process (default 8)"),
        ("RUNAI_STREAMER_CHUNK_BYTESIZE", str(STREAMER_CHUNK_BYTES), "32 MiB reads (default 8 MiB)"),
        ("RUNAI_STREAMER_MEMORY_LIMIT", str(buffer_gib * 2**30),
         f"{buffer_gib} GiB read-ahead buffer for the pod, while loading (default 40 GB)"),
    ]


def with_platform_env(weights_gb: float, recipe_env: tuple[tuple[str, str], ...] = (), *,
                      streamed: bool = False, pod_weights_gb: float | None = None) -> dict[str, str]:
    """The environment one serving pool runs with: the recipe's, plus the
    platform's large-model start timeout and streamer settings. Used to split
    the common environment of disaggregated pools from each role's own."""
    env = dict(recipe_env)
    large = weights_gb >= STREAM_ADVICE_MIN_GIB
    if large and _int(env.get(ENGINE_READY_TIMEOUT_ENV)) < ENGINE_READY_TIMEOUT_S:
        env[ENGINE_READY_TIMEOUT_ENV] = str(ENGINE_READY_TIMEOUT_S)
    if large and streamed:
        share = weights_gb if pod_weights_gb is None else pod_weights_gb
        for k, v, _why in streamer_env(share):
            env.setdefault(k, v)
    return env


def extra_env_lines(weights_gb: float, recipe_env: tuple[tuple[str, str], ...] = (), *,
                    streamed: bool = False, pod_weights_gb: float | None = None) -> list[str]:
    """The manifest's extraEnv block: the model recipe's variables, an hour to
    start for a model of 100 GiB or more of weights and, when such a model is
    streamed from the cache, the streamer's tuned settings (`pod_weights_gb`:
    the share one pod loads, the whole model unless it spans nodes). Empty
    when there is nothing to set."""
    from .render import _yaml_scalar
    env = dict(recipe_env)
    large = weights_gb >= STREAM_ADVICE_MIN_GIB
    # A large model gets at least an hour to start, also when its recipe gives
    # less: the recipe's value suits a fast load, the hour a slow one.
    raise_timeout = large and _int(env.get(ENGINE_READY_TIMEOUT_ENV)) < ENGINE_READY_TIMEOUT_S
    lines = [f"    {k}: {_yaml_scalar(v)}   # from the model's recipe" for k, v in recipe_env
             if not (raise_timeout and k == ENGINE_READY_TIMEOUT_ENV)]
    if raise_timeout:
        lines.append(f'    {ENGINE_READY_TIMEOUT_ENV}: "{ENGINE_READY_TIMEOUT_S}"   '
                     f"# large weights: allow an hour to load (vLLM's default is 600 s)")
    if large and streamed:
        share = weights_gb if pod_weights_gb is None else pod_weights_gb
        lines += [f'    {k}: "{v}"   # {why}' for k, v, why in streamer_env(share) if k not in env]
    return ["  extraEnv:   # environment of the vLLM container", *lines] if lines else []


def complete_marker_key(model_id: str) -> str:
    return f"{WEIGHTS_ROOT}/.complete/{model_id}.json"


def cache_bucket() -> str:
    return os.environ.get(BUCKET_ENV, "").strip()


def weights_cached(bucket: str, model_id: str, client=None) -> bool | None:
    """True when the model's complete copy is in `bucket`, False when it is not,
    None when that cannot be told (no credentials, no access, no network)."""
    try:
        if client is None:
            import boto3  # only needed when a bucket is known
            client = boto3.client("s3")
        client.head_object(Bucket=bucket, Key=complete_marker_key(model_id))
        return True
    except Exception as e:  # noqa: BLE001 — every failure is either "absent" or "unknown"
        code = str(((getattr(e, "response", None) or {}).get("Error") or {}).get("Code", ""))
        return False if code in ("404", "NoSuchKey", "NotFound") else None
