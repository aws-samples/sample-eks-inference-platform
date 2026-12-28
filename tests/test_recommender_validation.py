"""The step model's speed against every trusted measurement.

Each entry is one benchmark run: a model as new-model reads it (snapshots in
fixtures/model_specs, captured with capture.py), the instance and the layout
it was deployed with, and the per-user decode speed measured at 1 / 8 / 32 / 64
concurrent users: 256-token streamed answers to a short prompt, directly
against vLLM, decode after the first token, with nothing else on the model
(checked against LiteLLM's spend log). Speculative runs carry their draft's
measured acceptance (vLLM's spec_decode counters).

The estimate is the step model's for that deployed layout, without prompt
interference (what a benchmark measures; new-model's own figure also counts
other users' prompts). Which layout new-model picks is tested elsewhere
(test_no_pipeline_inside_a_node.py, test_recipe_gpu_types.py, ...).

These runs are the ones the step model was fitted on, so TOLERANCE (30%) is
the in-sample error; for a model not measured, new-model states a band of
throughput.SPEED_UNCERTAINTY (35%, from leave-one-out). A point the model
misses beyond TOLERANCE is marked expected-to-fail (strict: when a refit makes
it pass, the mark must go). Runs that something disturbed are not used:
UNTRUSTED says why.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from recommend_instance import arch, catalog, throughput as th
from recommend_instance.model import ModelSpec

SPECS = Path(__file__).resolve().parent / "fixtures" / "model_specs"
TOLERANCE = 0.30
INSTANCE = {i.name: i for i in catalog.INSTANCES}
USERS = (1, 8, 32, 64)


@dataclasses.dataclass(frozen=True)
class Run:
    label: str
    model: str
    instance: str
    quant: str
    tp: int
    dp: int
    ep: bool
    measured: tuple            # per-user tok/s at USERS
    source: str
    # When speculative: drafted tokens, accepted per step, the draft's weights
    # (GiB, its Hugging Face files) and its forward passes per step.
    draft: tuple = ()
    known_off: tuple = ()      # users the model is known to miss beyond TOLERANCE


ERGO, QWEN4, GPTOSS, LLAMA = ("Amazon-FMR/Ergo", "Qwen/Qwen4-35B-A3B", "openai/gpt-oss-120b",
                              "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic")
QWEN3 = "Qwen/Qwen3-30B-A3B"
NANO, FLASH = "mistralai/NemoChonk-Nano-95B-A7B-Preview", "mistralai/NemoChonk-Flash-422B-A24B-Preview"
STK, USW2 = "Stockholm, 2026-12-05/06", "us-west-2, 2026-12-06"
BENCH, BENCH2 = "us-west-2 bench, 2026-12-19", "us-west-2 bench, 2026-12-20"
DSPARK_GIB = 6.031             # Amazon-FMR/Ergo-dspark: a block drafter, one pass per step
RUNS = (
    Run("ergo-h200", ERGO, "p5e.48xlarge", "mxfp4", 4, 2, True, (56.6, 49.4, 35.9, 28.6), STK),
    Run("ergo-h200-usw2", ERGO, "p5e.48xlarge", "mxfp4", 4, 2, True, (57, 49, 36, 29), USW2),
    Run("ergo-b300", ERGO, "p6-b300.48xlarge", "mxfp4", 8, 1, True, (104, 101, 96, 84), USW2),
    Run("qwen4-b200", QWEN4, "p6-b200.48xlarge", "bf16", 1, 1, False, (254.0, 202.5, 161.6, 138.9), STK),
    Run("gptoss-h100", GPTOSS, "p5.4xlarge", "mxfp4", 1, 1, False, (213, 182, 128, 91), USW2),
    # held out at first (predicted 150 / 112 / 78 / 61 before it ran), then fitted on
    Run("qwen3-h100", QWEN3, "p5.4xlarge", "bf16", 1, 1, False, (213.8, 162.3, 119.9, 96.5), USW2),
    Run("llama70-h100", LLAMA, "p5.48xlarge", "fp8", 8, 1, False, (132, 123, 120, 93), USW2),
    # with speculative decoding
    Run("ergo-h200+dspark", ERGO, "p5e.48xlarge", "mxfp4", 4, 2, True, (122.7, 75.9, 45.4, 31.7), STK,
        draft=(8, 1.93, DSPARK_GIB, 1)),
    Run("ergo-h200+dspark-usw2", ERGO, "p5e.48xlarge", "mxfp4", 4, 2, True, (113, 75, 44, 32), USW2,
        draft=(8, 1.92, DSPARK_GIB, 1)),
    Run("ergo-h200en+dspark", ERGO, "p5en.48xlarge", "mxfp4", 4, 2, True, (122.2, 76.0, 44.7, 31.8), USW2,
        draft=(8, 1.93, DSPARK_GIB, 1)),
    Run("ergo-b300+dspark", ERGO, "p6-b300.48xlarge", "mxfp4", 8, 1, True, (256, 230, 120, 110), USW2,
        draft=(8, 1.94, DSPARK_GIB, 1), known_off=(64,)),
    Run("gptoss-h100+eagle3", GPTOSS, "p5.4xlarge", "mxfp4", 1, 1, False, (214, 170, 90, 46), USW2,
        draft=(7, 1.53, 1.466, 7)),
    Run("llama70-h100+eagle3", LLAMA, "p5.48xlarge", "fp8", 8, 1, False, (272, 230, 182, 125), USW2,
        draft=(3, 1.41, 4.571, 3)),
    # One user only, through LiteLLM (1,500-token streamed answers with
    # reasoning, decode after the first token), MTP with 3 drafted tokens: the
    # draft is the model's own layers (no weights of its own), one pass per
    # token. Nano as DP8 without expert parallelism: every engine steps with
    # the MoE layers' collectives across all 8 GPUs (2026-12-19 until then:
    # estimated as 8 independent engines, 289 tok/s at this acceptance).
    Run("nemochonk-nano-h200en-dp8+mtp", NANO, "p5en.48xlarge", "mxfp4", 1, 8, False, (180,), BENCH,
        draft=(3, 0.77, 0.0, 3)),
    Run("nemochonk-flash-h200en+mtp", FLASH, "p5en.48xlarge", "mxfp4", 4, 2, False, (188,), BENCH,
        draft=(3, 1.26, 0.0, 3)),
    # One RTX PRO 6000 (g7e, Spot), the same way, 2026-12-20; vLLM ran the
    # MXFP4 experts with Marlin (MarlinExperts in its log). Estimated 121 / 163
    # before the RTX PRO factor.
    Run("nemochonk-nano-rtx6000", NANO, "g7e.4xlarge", "mxfp4", 1, 1, False, (77,), BENCH2),
    Run("nemochonk-nano-rtx6000+mtp", NANO, "g7e.4xlarge", "mxfp4", 1, 1, False, (82,), BENCH2,
        draft=(3, 0.77, 0.0, 3)),
)
UNTRUSTED = {
    "Ergo 2026-12-03 / 05 (39.7 / 28.7 / 19.6 / 15.3; 30.0 / 29.4 / 19.5 / 20.0)":
        "a 4-core CPU limit and an agent's 830k-token requests on the same model",
    "Ergo 2026-12-06 before 10:27 UTC (Stockholm)": "an agent's requests on the same model (LiteLLM spend log)",
}


def spec(model_id: str) -> ModelSpec:
    doc = json.loads((SPECS / (model_id.replace("/", "__") + ".json")).read_text(encoding="utf-8"))
    if doc.get("attn"):
        doc["attn"] = arch.Attention(**doc["attn"])
    return ModelSpec(**doc)


def estimate(run: Run, users: int) -> float:
    p = th.step_profile(INSTANCE[run.instance], spec(run.model), run.quant, "fp16", tp=run.tp, dp=run.dp,
                        context=1024, expert_parallel=run.ep)
    if run.draft:
        drafted, accepted, gib, passes = run.draft
        p = th.with_speculative(p, drafted, accepted, draft_bytes=gib * 2**30, passes=passes)
    return th.per_user_tok_s(0, users, p)


def _points():
    for run in RUNS:
        for users, measured in zip(USERS, run.measured):
            marks = [pytest.mark.xfail(strict=True, reason="known miss: " + run.source)] if users in run.known_off else []
            yield pytest.param(run, users, measured, marks=marks, id=f"{run.label}-{users}u")


@pytest.mark.parametrize("run, users, measured", list(_points()))
def test_the_estimate_is_within_tolerance(run, users, measured):
    est = estimate(run, users)
    assert abs(est - measured) <= TOLERANCE * measured, f"{est:.1f} tok/s estimated, {measured} measured ({run.source})"


def test_the_whole_set_is_close():
    """Over every point, misses included: the error a user should expect."""
    errs = [(estimate(r, u) - m) / m for r in RUNS for u, m in zip(USERS, r.measured)]
    rms = (sum(e * e for e in errs) / len(errs)) ** 0.5
    assert rms < 0.17, f"rms {rms:.1%} over {len(errs)} points"


def test_every_snapshot_is_used():
    assert {p.stem for p in SPECS.glob("*.json")} == {r.model.replace("/", "__") for r in RUNS}
