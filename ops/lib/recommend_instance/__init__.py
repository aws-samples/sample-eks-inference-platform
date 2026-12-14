"""recommend-instance.py — Right-size EC2 GPU instances for an LLM on this EKS platform.

Reads model architecture from HuggingFace, estimates VRAM requirements, and
weighs every way to serve the model in the region: one node of each GPU
instance type, and groups of 2 to 8 nodes. A recipe with its own vLLM image
puts the GPUs it was published for first; otherwise the cheapest option at a
usable speed wins, one node before a group (choice.py). The output lists the
alternatives with what sets them apart. Each option gets the right parallelism
(TP, PP, DP) based on vLLM best practices and GPU interconnect topology.
Adds a bandwidth-aware throughput model on top of VRAM sizing:
  - HBM bandwidth in the instance catalog → decode tok/s estimation
  - Per-instance single-stream + concurrent tok/s/user estimates
  - --target-tok-s SLO validation in fleet mode (escalates to faster GPUs if needed)
  - Quant ↔ hardware compatibility warnings (e.g. fp8 needs Ada/Hopper)
  - max_num_seqs emitted in the generated YAML
  - MoE bandwidth annotation (active vs total params)

With --users, each instance type is sized as a fleet: the replicas it needs for
the users at a usable speed, or at --target-tok-s when set. The default tier is
VLLMEndpoint; use --tier llm-d for autoscaling, or --tier llm-d-disagg for a
recipe-backed prefill/decode split.

Parallelism strategy (per https://docs.vllm.ai/en/latest/serving/parallelism_scaling/):
  - Tensor Parallelism (TP): shards each layer's weights across GPUs (prefers NVLink)
  - Pipeline Parallelism (PP): assigns layer groups to pipeline stages (any interconnect)
  - TP×PP: combines both for large multi-GPU deployments
  - TP requires num_attention_heads to be evenly divisible by tp_degree

Throughput model (per https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html):
  - Decode is memory-bandwidth-bound: tok/s ≈ HBM_bandwidth / params_streamed_per_token
  - For MoE, only active experts are streamed per token (effective bandwidth is higher)
  - Per-user throughput decays with concurrency along a ~1/sqrt(N) curve up to
    saturation, then ~1/N. Estimates here are first-order (±25%); validate by
    running `vllm bench serve` against a real deployment.

Examples:

  # Quick check — what GPU fits a 4B model?
  ./platformctl new-model google/gemma-3-4b-it

  # 8B model with 16K context, 8 concurrent users per instance
  ./platformctl new-model meta-llama/Llama-3.1-8B-Instruct --seq 16384 --users 8

  # Quantised 32B model — int4 cuts VRAM in half
  ./platformctl new-model Qwen/Qwen2.5-32B-Instruct --quant int4

  # 50 concurrent users — a fixed-replica VLLMEndpoint (add --tier llm-d to autoscale)
  ./platformctl new-model meta-llama/Llama-3.1-8B-Instruct --users 50

  # 100 users with latency SLO — forces faster GPUs and more replicas
  ./platformctl new-model Qwen/Qwen2.5-7B-Instruct --users 100 --target-tok-s 25

  # Pin to TP=4, only show in-cluster options, machine-readable output
  ./platformctl new-model meta-llama/Llama-3.1-70B-Instruct --tp 4 --in-cluster-only --json

  # Gated model (needs HuggingFace token)
  HF_TOKEN=hf_... ./platformctl new-model google/gemma-3-27b-it

  # Budget-conscious: cap at $5/hr per instance
  ./platformctl new-model Qwen/Qwen2.5-32B-Instruct --quant int4 --max-price 5

  # Recommend AND deploy: write the YAML, commit, and push (ArgoCD picks it up),
  # then follow it until it answers a test request (--no-wait: return at once)
  ./platformctl new-model Qwen/Qwen2.5-1.5B-Instruct --deploy

  # Follow a deployed model again: where it is, or why it is stuck
  ./platformctl new-model --status qwen2-5-1-5b-instruct

  # Choose the serving tier. Default auto: VLLMEndpoint. llm-d adds
  # KV/prefix/load-aware routing and autoscaling (scale to zero with
  # --min-replicas 0); llm-d-disagg needs the recipe's pd_cluster rendering:
  ./platformctl new-model Qwen/Qwen2.5-32B-Instruct --workload chat --users 100 --tier llm-d

  # Remove a deployed model: delete its YAML, commit, push (ArgoCD prunes it,
  # LiteLLM deregisters it). No model lookup — just the name.
  ./platformctl new-model --undeploy qwen2-5-1-5b-instruct"""

from .cli import main

__all__ = ["main"]
