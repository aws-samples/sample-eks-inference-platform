"""Decode speed as the time of one engine step.

Until 2026-12-05 multi-GPU speed was the one-GPU roofline times a fixed factor
per tensor-parallel degree (PCIe TP2 0.5, TP4 0.25): two GPUs were no faster
than one, and Qwen3-32B on 4x L4 came out at 3 tok/s. That table was fitted to
one small model, where the per-step communication dominates. Now a step is

    max(memory, compute) + communication

- memory: the weights the batch reads (for an MoE the non-expert weights plus
  the experts its tokens touch) and every sequence's KV cache, over tp GPUs'
  bandwidth;
- compute: 2 x active parameters per sequence, over tp GPUs' dense TFLOPS;
- communication: per layer, the tensor-parallel all-reduce, and with expert
  parallelism the all-to-all of the MoE layers.

Anchors: gemma-3-12b TP4 on A100 (NVLink) measured 87 tok/s; Amazon-FMR/Ergo
TP4 x DP2 with expert parallelism on 8x H200 measured 39.7 / 28.7 / 19.6 /
15.3 tok/s per user at 1 / 8 / 32 / 64 users (2026-12-03); one-GPU dense speeds
were validated on L4 and L40S and do not change.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from recommend_instance import arch, catalog
from recommend_instance.model import ModelSpec
from recommend_instance.throughput import (
    max_num_seqs, per_user_tok_s, single_stream_decode_tok_s, step_profile,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf_configs"


def inst(name):
    return next(i for i in catalog.INSTANCES if i.name == name)


def dense(params, layers, hidden, heads, kv, head_dim=128):
    return ModelSpec(model_id="o/m", params=int(params), num_layers=layers, hidden_size=hidden,
                     num_heads=heads, num_kv_heads=kv, head_dim=head_dim, vocab_size=150000,
                     max_position=32768, architecture="X")


def from_config(name, params, **kw):
    c = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    m = arch.moe(c, params)
    return ModelSpec(model_id=name, params=params, num_layers=c["num_hidden_layers"], hidden_size=c["hidden_size"],
                     num_heads=c["num_attention_heads"], num_kv_heads=c["num_key_value_heads"],
                     head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
                     vocab_size=c.get("vocab_size", 150000), max_position=c["max_position_embeddings"],
                     architecture=c["architectures"][0], is_moe=m.experts > 1, num_experts=m.experts,
                     active_experts=m.active, attn=arch.attention(c), active_params=m.active_params,
                     expert_params=m.expert_params, **kw)


QWEN7B = dense(7.6e9, 28, 3584, 28, 4)
QWEN32B = dense(32.8e9, 64, 5120, 64, 8)
GEMMA12B = dense(12.2e9, 48, 3840, 16, 8, head_dim=256)


class TestOneGpuUnchanged:
    def test_dense_on_one_l4(self):
        assert single_stream_decode_tok_s(inst("g6.2xlarge"), QWEN7B, "bf16", 1) == pytest.approx(12.8, rel=0.03)

    def test_dense_on_one_l40s(self):
        assert single_stream_decode_tok_s(inst("g6e.xlarge"), QWEN7B, "bf16", 1) == pytest.approx(36.7, rel=0.05)


class TestTensorParallel:
    def test_the_nvlink_anchor(self):
        tok_s = single_stream_decode_tok_s(inst("p4d.24xlarge"), GEMMA12B, "bf16", 4, tp_degree=4)
        assert tok_s == pytest.approx(87, rel=0.12)

    def test_four_l4_are_not_slower_than_one(self):
        tp4 = single_stream_decode_tok_s(inst("g6.12xlarge"), QWEN32B, "bf16", 4, tp_degree=4)
        assert 8 <= tp4 <= 14                          # bandwidth alone: 18; was 3.0

    def test_two_gpus_are_faster_than_one(self):
        one = single_stream_decode_tok_s(inst("g7e.4xlarge"), QWEN32B, "bf16", 1)
        two = single_stream_decode_tok_s(inst("g7e.12xlarge"), QWEN32B, "bf16", 2, tp_degree=2)
        assert two > one * 1.25


class TestErgo:
    ERGO = from_config("Amazon-FMR_Ergo", 1_105_550_933_760, checkpoint_quant="mxfp4",
                       checkpoint_quant_method="mxfp4", checkpoint_bytes=625_993_710_592)

    def profile(self):
        return step_profile(inst("p5e.48xlarge"), self.ERGO, "mxfp4", "fp16", tp=4, pp=1, dp=2,
                            context=1024, expert_parallel=True)

    # Direct, 256-token answers, 12 CPU cores, no other traffic (Stockholm,
    # 2026-12-06). The first fit (39.7 / 28.7 / 19.6 / 15.3, 2026-12-03)
    # measured Ergo under a 4-core CPU limit and with an agent's requests running.
    @pytest.mark.parametrize("users,measured", [(1, 56.6), (8, 49.4), (32, 35.9), (64, 28.6)])
    def test_per_user_speed_under_load(self, users, measured):
        p = self.profile()
        # the joint fit over five models misses Ergo on H200 by up to 21% at the ends
        assert per_user_tok_s(0, users, p) == pytest.approx(measured, rel=0.25)

    def test_the_expert_parallel_efficiency_is_for_expert_parallel_layouts(self):
        from recommend_instance import throughput as th
        ep = self.profile()
        no_ep = step_profile(inst("p5e.48xlarge"), self.ERGO, "mxfp4", "fp16", tp=4, pp=1, dp=2,
                             context=1024, expert_parallel=False)
        assert ep.experts_s * th.MOE_EXPERT_EFFICIENCY_EP == pytest.approx(
            no_ep.experts_s * th.MOE_EXPERT_EFFICIENCY)


class TestLoad:
    def test_long_contexts_read_more_kv_and_are_slower(self):
        short = step_profile(inst("g6e.xlarge"), QWEN7B, "bf16", "fp16", tp=1, pp=1, context=1024)
        long_ = step_profile(inst("g6e.xlarge"), QWEN7B, "bf16", "fp16", tp=1, pp=1, context=16384)
        assert per_user_tok_s(0, 64, long_) < 0.75 * per_user_tok_s(0, 64, short)

    def test_a_large_batch_is_bound_by_compute(self):
        # One H100 (vLLM runs up to 1024 sequences there), short contexts.
        p = step_profile(inst("p5.48xlarge"), QWEN7B, "bf16", "fp16", tp=1, pp=1, context=64)
        memory_only = 1 / (p.weights_s + 1024 * p.kv_s_per_seq)
        assert 1024 * p.compute_s_per_seq > p.weights_s + 1024 * p.kv_s_per_seq   # compute binds here
        assert per_user_tok_s(0, 1024, p) < 0.5 * memory_only

    def test_one_user_matches_the_single_stream(self):
        p = step_profile(inst("g6.2xlarge"), QWEN7B, "bf16", "fp16", tp=1, pp=1)
        assert per_user_tok_s(0, 1, p) == pytest.approx(
            single_stream_decode_tok_s(inst("g6.2xlarge"), QWEN7B, "bf16", 1), rel=0.02)

    def test_moe_reads_its_active_weights_not_a_fixed_share(self):
        gpt_oss = from_config("openai_gpt-oss-120b", 116_800_000_000, checkpoint_quant="mxfp4",
                              checkpoint_quant_method="mxfp4", checkpoint_bytes=65_000_000_000)
        # one H100, one user: measured 213 tok/s (us-west-2, 2026-12-06, nothing else running); the
        # active weights, the touched experts and its 36 MoE layers' fixed work, not a fixed share
        assert single_stream_decode_tok_s(inst("p5.4xlarge"), gpt_oss, "mxfp4", 1) == pytest.approx(213, rel=0.25)


class TestVllmLimits:
    @pytest.mark.parametrize("name,seqs", [("g6e.xlarge", 256), ("g6.2xlarge", 256), ("p4de.24xlarge", 256),
                                           ("p5.48xlarge", 1024), ("p5e.48xlarge", 1024)])
    def test_max_num_seqs_per_engine(self, name, seqs):
        # vLLM v0.33 arg_utils: 1024 on GPUs of 70 GiB or more except A100, else 256
        assert max_num_seqs(inst(name)) == seqs
