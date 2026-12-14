"""What a review of new-model on five models found wrong (2026-12-09).

new-model ran on Qwen2.5-0.5B, Phi-4-mini, Qwen3-32B, Llama-3.3-70B FP8 and
gpt-oss-120b, and its figures were checked against the checkpoints, the memory
math and the 2026-12-06 benchmarks (test_recommender_validation.py):

- Other users' prompts: the pauses of all of an engine's users were set
  against one answer that did not include them, so at 64 users the speed came
  out about half of what the same model gives (Llama-3.3-70B on 8 x H100:
  29 tok/s each), and a faster GPU came out slower (8 x H200: 25).
- Speculative decoding: the draft's own forward passes cost nothing, so
  gpt-oss-120b + Eagle3 on one H100 came out 1.3x faster for one user
  (measured 1.0x) and new-model used the draft there. With the prompts' share
  overstated, Llama's draft went off at 32 and 64 users (measured 1.5x and
  1.3x). Still missed: Ergo + DSpark at 64 users (measured 1.1-1.3x, the step
  model says ~0.85x).
- Blackwell's tensor-parallel exchange carried Ergo's expert-parallel one, so
  a dense model on 8 x B300 came out slower than on 8 x H200.
- A10G, L4 and L40S were counted with the memory they are sold with (24 and
  48 GB), not what EC2 reports (22,888 and 45,776 MiB).
- A model whose attention heads do not divide over a node got pipeline stages
  (Qwen2.5-0.5B: PP8) instead of copies.
- A small model's step had no floor: 2,200 tok/s for Qwen2.5-0.5B on an H100.
- Option notes said the option's own split ("tensor-parallel across 8 GPUs")
  where the recipe's layout (DP8) is deployed.
"""
from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import replace

import pytest

import test_recommender_validation as v
from recommend_instance import catalog, cli, recipes, speculative
from recommend_instance import summary_parts as sp
from recommend_instance import throughput as th
from recommend_instance.layout import Deployed
from recommend_instance.model import ModelSpec
from recommend_instance.recipes import Layout
from recommend_instance.recommend import _deployed, _valid_parallelism_configs, find_options
from test_default_output import dense, new_model  # noqa: F401  (fixture)

INSTANCE = v.INSTANCE


def llama_tp8(instance: str, *, prompt: int = 768) -> th.StepProfile:
    return th.step_profile(INSTANCE[instance], v.spec(v.LLAMA), "fp8", "fp16", tp=8, context=1024,
                           input_tokens=prompt, output_tokens=256)


class TestOtherUsersPrompts:
    # Ergo + DSpark on 8 x H200 (TP4 x DP2), 256-token answers, each user
    # re-sending its own context; per-user decode after the first token
    # (us-west-2, 2026-12-06). The prefix cache mostly missed there; on B300
    # the re-sent contexts hit it, which new-model does not count on.
    @pytest.mark.parametrize("context, users, measured", [(8600, 16, 35), (8600, 64, 11),
                                                          (34000, 8, 42), (34000, 32, 10)])
    def test_long_prompts_on_h200(self, context, users, measured):
        p = th.step_profile(INSTANCE["p5e.48xlarge"], v.spec(v.ERGO), "mxfp4", "fp16", tp=4, dp=2,
                            context=context, expert_parallel=True, input_tokens=context, output_tokens=256)
        p = th.with_speculative(p, 8, 1.93, draft_bytes=v.DSPARK_GIB * 2**30, passes=1)
        assert th.per_user_tok_s(0, users, p) == pytest.approx(measured, rel=th.SPEED_UNCERTAINTY)

    def test_a_users_own_prompt_is_its_wait_not_its_speed(self):
        p = llama_tp8("p5.48xlarge")
        assert th.per_user_tok_s(0, 1, p) == pytest.approx(th.per_user_tok_s(0, 1, replace(p, prefill_s=0.0)))

    def test_a_faster_gpu_is_not_slower(self):
        assert th.per_user_tok_s(0, 64, llama_tp8("p5e.48xlarge")) >= th.per_user_tok_s(0, 64, llama_tp8("p5.48xlarge"))

    def test_the_prompts_take_a_share_not_nearly_all(self):
        # 64 prompts of 768 tokens take ~1.7 s of the engine per 256-token
        # round that decodes in ~2.4 s: ~40%, not the 74% it was.
        p = llama_tp8("p5.48xlarge")
        share = 1 - th.per_user_tok_s(0, 64, p) / th.per_user_tok_s(0, 64, replace(p, prefill_s=0.0))
        assert 0.3 < share < 0.5


def _eagle(drafted: int, model: str = "org/draft") -> tuple[str, str]:
    return (speculative.SPECULATIVE_FLAG,
            json.dumps({"method": "eagle3", "model": model, "num_speculative_tokens": drafted}))


class TestTheDraftsOwnPasses:
    def test_one_pass_per_drafted_token_or_one_for_a_block(self):
        dspark = (speculative.SPECULATIVE_FLAG, '{"method":"dspark","model":"o/d","num_speculative_tokens":8}')
        assert speculative.draft_passes(_eagle(7)) == 7 and speculative.draft_passes(dspark) == 1

    def test_they_read_the_drafts_weights(self):
        p = th.step_profile(INSTANCE["p5.4xlarge"], v.spec(v.GPTOSS), "mxfp4", "fp16", context=1024)
        free = th.with_speculative(p, 7, 1.53)
        paid = th.with_speculative(p, 7, 1.53, draft_bytes=1.466 * 2**30)
        assert th.step_time(paid, 1, 8) - th.step_time(free, 1, 8) == pytest.approx(
            7 * 1.466 * 2**30 / (INSTANCE["p5.4xlarge"].hbm_bandwidth_tb_s * 1e12 * 0.65), rel=0.01)


# Each speculative run and the run without its draft (the same deployment;
# p5en has none, so the us-west-2 H200 one).
WITHOUT = {"ergo-h200+dspark": "ergo-h200", "ergo-h200+dspark-usw2": "ergo-h200-usw2",
           "ergo-h200en+dspark": "ergo-h200-usw2", "ergo-b300+dspark": "ergo-b300",
           "gptoss-h100+eagle3": "gptoss-h100", "llama70-h100+eagle3": "llama70-h100"}


def _gain_points():
    runs = {r.label: r for r in v.RUNS}
    for label, plain in WITHOUT.items():
        run = runs[label]
        for users, on, off in zip(v.USERS, run.measured, runs[plain].measured):
            # Known miss: Ergo + DSpark at 64 users measured 1.1-1.3x, the step
            # model says ~0.85x (its compute at 64 x 9 tokens a step is too slow)
            marks = ([pytest.mark.xfail(strict=True, reason="the step model's known miss for Ergo at 64 users")]
                     if label.startswith("ergo") and users == 64 and on / off >= 1.10 else [])
            yield pytest.param(run, users, on / off, marks=marks, id=f"{label}-{users}u")


@pytest.mark.parametrize("run, users, measured_gain", list(_gain_points()))
def test_the_draft_is_used_where_it_measured_a_gain(run, users, measured_gain):
    """Used where it measured 10% or more, not where it lost 5% or more."""
    with_draft = v.estimate(run, users)
    without = v.estimate(replace(run, draft=()), users)
    used = speculative.pays("auto", with_draft, without)
    if measured_gain >= 1.10:
        assert used, f"{with_draft / without:.2f}x estimated, {measured_gain:.2f}x measured"
    elif measured_gain <= 0.95:
        assert not used, f"{with_draft / without:.2f}x estimated, {measured_gain:.2f}x measured"


def test_other_users_prompts_do_not_turn_a_gain_off():
    """The draft is decided on decoding: other users' prompts pause the answers
    as long with it as without, so they shrink the gain but never reverse it.
    Llama-3.3-70B + Eagle3 on 8 x H100 at 64 users measured 1.34x; with
    new-model's default 768-token prompts the diluted estimate is ~1.03x (under
    MIN_GAIN), decoding ~1.06x."""
    m = v.spec(v.LLAMA)
    opts = [o for o in find_options(90.0, m.num_heads, None, False, 0.10, {}, 1e9, model=m, weight_q="fp8",
                                    users=64, context=1024, input_tokens=768, output_tokens=256)
            if o.instance.name == "p5.48xlarge"]
    recipe = recipes.Recipe(architecture="LlamaForCausalLM", source="", checked="",
                            speculative=_eagle(3, "RedHatAI/Llama-3.3-70B-Instruct-speculator.eagle3"))
    args = Namespace(speculative_on=True, speculative="auto", users=64, draft_gib=4.571)
    [o] = cli._with_speculative(opts, recipe, args)
    assert o.speculative


class TestBlackwell:
    def test_a_dense_model_is_not_slower_on_b300_than_on_h200(self):
        def one_user(name):
            return th.single_stream_decode_tok_s(INSTANCE[name], v.spec(v.LLAMA), "fp8", 8, tp_degree=8)
        assert one_user("p6-b300.48xlarge") > one_user("p5e.48xlarge")

    def test_ergos_exchange_on_b300_is_what_was_measured(self):
        m = v.spec(v.ERGO)
        p = th.step_profile(INSTANCE["p6-b300.48xlarge"], m, "mxfp4", "fp16", tp=8, expert_parallel=True)
        assert p.comm_s == pytest.approx(m.num_layers * 0.08e-3 + th.MOE_STEP_OVERHEAD_S)


# EC2 DescribeInstanceTypes, GpuInfo.Gpus[0].MemoryInfo.SizeInMiB (us-west-2, 2026-12-09).
EC2_GPU_MIB = {"T4": 16384, "A10G": 22888, "L4": 22888, "L40S": 45776, "RTX PRO 4500": 32768,
               "RTX PRO 6000": 98304, "A100 40GB": 40960, "A100 80GB": 81920, "H100 80GB": 81920,
               "H200 141GB": 144384, "B200 180GB": 183359, "B300 288GB": 275040}


class TestGpuMemory:
    @pytest.mark.parametrize("inst", catalog.INSTANCES, ids=lambda i: i.name)
    def test_never_more_than_ec2_reports(self, inst):
        assert inst.vram_gb * 1024 <= EC2_GPU_MIB[inst.gpu]

    @pytest.mark.parametrize("inst", catalog.INSTANCES, ids=lambda i: i.name)
    def test_a_floor_of_all_of_it_still_admits_the_gpu(self, inst):
        # the RGDs' rule: instance-gpu-memory Gt ((minVramPerGpuGiB - 1) * 1024 - 1)
        assert (inst.vram_gb - 1) * 1024 - 1 < EC2_GPU_MIB[inst.gpu]

    def test_shown_as_sold(self):
        l4 = next(i for i in catalog.INSTANCES if i.gpu == "L4")
        assert sp.gpu_label(l4) == "L4 24 GB"


def qwen05b() -> ModelSpec:
    # Qwen2.5-0.5B-Instruct: 14 attention heads, 2 KV heads, 24 layers
    return ModelSpec(model_id="Qwen/Qwen2.5-0.5B-Instruct", params=494_032_768, num_layers=24, hidden_size=896,
                     num_heads=14, num_kv_heads=2, head_dim=64, vocab_size=151936, max_position=32768,
                     architecture="Qwen2ForCausalLM")


class TestHeadsThatDoNotDivide:
    def test_copies_when_they_fit(self):
        m = qwen05b()
        o = next(o for o in find_options(1.2, m.num_heads, None, False, 0.10, {}, 1e9, model=m, users=1)
                 if o.instance.name == "p5.48xlarge")
        assert o.pp_degree == 1 and o.dp_degree > 1 and o.total_gpus == 8

    def test_stages_when_copies_do_not_fit(self):
        # 6 heads: at most TP2, and 300 GB over two 80 GB GPUs does not fit
        m = replace(qwen05b(), params=150_000_000_000, num_heads=6, num_kv_heads=2)
        o = next(o for o in find_options(300.0, m.num_heads, None, False, 0.10, {}, 1e9, model=m, users=1)
                 if o.instance.name == "p5.48xlarge")
        assert o.pp_degree > 1 and o.dp_degree == 1

    def test_heads_that_divide_get_no_copies_or_stages(self):
        assert _valid_parallelism_configs(INSTANCE["p5.48xlarge"], 32, None) == [(8, 1, 1)]


class TestMinimumStep:
    def test_a_tiny_model_on_a_fast_gpu(self):
        assert th.single_stream_decode_tok_s(INSTANCE["p5.4xlarge"], qwen05b(), "bf16", 1) == pytest.approx(
            1 / th.MIN_STEP_S)

    def test_a_model_that_reads_longer_is_unchanged(self):
        step = th.step_profile(INSTANCE["g6.2xlarge"], qwen05b(), "bf16")
        assert th.step_time(step, 1) > th.MIN_STEP_S


def test_the_notes_say_how_the_recipe_splits_the_gpus():
    m = dense()
    o = next(o for o in find_options(20.0, m.num_heads, None, False, 0.10, {}, 1e9, model=m, users=1)
             if o.instance.name == "p5e.48xlarge")
    assert "tensor-parallel across 8 GPUs (NVLink)" in o.notes
    recipe_dp8 = Deployed(tp=1, dp=8, recipe_layout=Layout(tp=1, dp=8))
    deployed = _deployed(o, recipe_dp8, None, m, "bf16", 1, None)
    assert "8 data-parallel copies" in deployed.notes and not any("tensor-parallel" in n for n in deployed.notes)


def test_one_replica_is_not_replicas(new_model):  # noqa: F811
    # one RTX PRO 6000 holds them: a fleet of one
    out = new_model(["--users", "200"], dense())
    assert "serve 200 users" in out and "each at 200 concurrent users (estimated" in out
    assert "over 1 replicas" not in out
