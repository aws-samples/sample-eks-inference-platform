"""Speculative decoding from a model's recipe: when to use it, what it costs.

A recipe can document a draft model (`--speculative-config`): the draft
proposes several tokens, the model checks them in one step and keeps the ones
it would have produced, so the output does not change. It pays most while the
GPUs have compute to spare, with few requests running. Measured on Ergo with
its DSpark draft, 8 x H200, 12 cores, no other traffic, per user (Stockholm,
2026-12-06):

    users        1      8     32     64
    without   56.6   49.4   35.9   28.6
    with     122.7   75.9   45.4   31.7

The gain shrinks as the batch fills the GPUs, and can turn into a loss
(gpt-oss-120b + Eagle3 on one H100: no gain for one user, half the speed at
64). So it is used where the step model expects a gain at the users asked for
(pays), unless --speculative says otherwise; the draft's weights count in the
GPU memory. The speed comes from the model's own step
(throughput.with_speculative): each step runs the draft (its weights read
once per draft pass, draft_passes) and checks the drafted tokens, which costs
experts and compute, and yields 1 + the tokens accepted. Only the
acceptance is the draft's own: measured (ACCEPTED_MEASURED, or a recipe's
value), else ACCEPTED_DEFAULT.
"""
from __future__ import annotations

import dataclasses
import json
import re

SPECULATIVE_FLAG = "--speculative-config"
# Tokens accepted per step, measured with vLLM's spec_decode counters on
# generic benchmark prompts (2026-12-06), by draft model.
ACCEPTED_MEASURED = {
    "Amazon-FMR/Ergo-dspark": 1.93,                              # 8 drafted (H200 1.92, B300 1.94)
    "nvidia/gpt-oss-120b-Eagle3-v3": 1.53,                       # 7 drafted
    "RedHatAI/Llama-3.3-70B-Instruct-speculator.eagle3": 1.41,   # 3 drafted
}
# MTP drafts with the model's own layers (no draft model): by the model's
# recipe page. Bench, 2026-12-19, 3 drafted, on 8 x H200, answers with
# reasoning (through LiteLLM).
ACCEPTED_MEASURED_MTP = {
    "mistralai/NemoChonk-Nano-95B-A7B-Preview": 0.77,
    "mistralai/NemoChonk-Flash-422B-A24B-Preview": 1.26,
}
# For a draft not measured: the middle of the measured ones, never more than
# it drafts.
ACCEPTED_DEFAULT = 1.5
# Used where the step model expects at least this gain at the users asked for
# (gpt-oss-120b + Eagle3 measured no gain for one user and half the speed at
# 64: a fixed user limit cannot say that).
MIN_GAIN = 1.05
MODES = ("auto", "on", "off")
_HF_ID = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_WORD = re.compile(r"\A[A-Za-z0-9_.-]+\Z")


def drafted_tokens(args: tuple[str, ...]) -> int:
    """Tokens the draft proposes per step (num_speculative_tokens; 1 if unset)."""
    conf = json.loads(args[args.index(SPECULATIVE_FLAG) + 1])
    n = conf.get("num_speculative_tokens", 1)
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 1


def _measured(recipe) -> float:
    """This draft's measured acceptance (an MTP draft: its model's), else 0."""
    draft = draft_model(recipe.speculative)
    if draft:
        return ACCEPTED_MEASURED.get(draft, 0.0)
    page = (getattr(recipe, "source", "") or "").split("recipes.vllm.ai/")[-1]
    return ACCEPTED_MEASURED_MTP.get(page, 0.0)


def accepted(recipe) -> float:
    """Tokens accepted per step: this draft's measured value, else the
    default; never more than are drafted."""
    return min(drafted_tokens(recipe.speculative), _measured(recipe) or ACCEPTED_DEFAULT)


def is_measured(recipe) -> bool:
    return _measured(recipe) > 0


# Methods where the model drafts inside its own forward pass, with no draft
# model and no draft pass: the decoding the model was trained for (ZAYA1.5's
# single_forward: "one forward pass verifies the previous drafts and proposes
# the next 7"). Used unless --speculative off; not priced (nothing measured):
# the speed estimate is the plain decoding's.
SELF_DRAFT_METHODS = frozenset({"single_forward"})


def self_drafting(recipe) -> bool:
    args = tuple(getattr(recipe, "speculative", ()) or ())
    if SPECULATIVE_FLAG not in args or args.index(SPECULATIVE_FLAG) + 1 >= len(args):
        return False
    try:
        conf = json.loads(args[args.index(SPECULATIVE_FLAG) + 1])
    except ValueError:
        return False
    return isinstance(conf, dict) and conf.get("method", "") in SELF_DRAFT_METHODS


def enabled(recipe, mode: str) -> bool:
    """Whether the recipe's speculative decoding is a candidate (sized for; the
    options then keep it only where it pays at the expected load, see pays)."""
    return recipe is not None and bool(getattr(recipe, "speculative", ())) and mode != "off"


def pays(mode: str, with_spec: float, without: float) -> bool:
    """--speculative on always; auto where the step model expects MIN_GAIN."""
    return mode == "on" or (mode == "auto" and with_spec >= MIN_GAIN * without)


def draft_model(args: tuple[str, ...]) -> str:
    """The draft model's Hugging Face id in a checked speculative config; ""
    for a method without one (MTP: the model's own extra layers, already in its
    checkpoint and its sizing)."""
    return json.loads(args[args.index(SPECULATIVE_FLAG) + 1]).get("model", "")


# Methods whose draft proposes all its tokens in one forward pass. DSpark's
# draft predicts a block of tokens at once (Amazon-FMR/Ergo-dspark,
# rasyosef/Llama-3.2-1B-Instruct-DSpark: "block size 8"); EAGLE, EAGLE-3, MTP
# and a small draft model propose one token per pass.
BLOCK_DRAFT_METHODS = frozenset({"dspark"})


def draft_passes(args: tuple[str, ...]) -> int:
    """Forward passes the draft runs per step: one per drafted token, or one
    for a block drafter (BLOCK_DRAFT_METHODS)."""
    method = json.loads(args[args.index(SPECULATIVE_FLAG) + 1]).get("method", "")
    return 1 if method in BLOCK_DRAFT_METHODS else drafted_tokens(args)


def checked(args: tuple[str, ...]) -> tuple[str, ...]:
    """A recipe's speculative flags, refused (ValueError) unless the config is
    a JSON object with a method, a Hugging Face id if it names a model, and
    plain words, numbers or booleans: the site is external data."""
    if SPECULATIVE_FLAG not in args or args.index(SPECULATIVE_FLAG) + 1 >= len(args):
        raise ValueError("speculative decoding without a config")
    try:
        conf = json.loads(args[args.index(SPECULATIVE_FLAG) + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"speculative config is not JSON: {e}") from None
    if not isinstance(conf, dict):
        raise ValueError("speculative config is not a JSON object")
    # vLLM infers the method from the draft when only the draft is named
    # (the Gemma 4 recipes); a config with neither cannot run.
    if not isinstance(conf.get("method"), str) and not isinstance(conf.get("model"), str):
        raise ValueError("speculative config has no method")
    if "model" in conf and not (isinstance(conf["model"], str) and _HF_ID.match(conf["model"])):
        raise ValueError(f"speculative config: not a Hugging Face model id: {conf.get('model')!r}")
    for k, v in conf.items():
        if not _WORD.match(str(k)) or not (isinstance(v, (int, float, bool))
                                           or isinstance(v, str) and (_WORD.match(v) or _HF_ID.match(v))):
            raise ValueError(f"speculative config: unexpected value for {k!r}")
    return args


def with_draft(vram, draft_gib: float):
    """The GPU memory estimate with the draft's weights (GiB) added."""
    return dataclasses.replace(vram, overhead_gb=vram.overhead_gb + max(0.0, draft_gib))


def note(mode: str, users: int, on: bool, recipe=None) -> str:
    """What new-model says about the recipe's speculative decoding."""
    if on and self_drafting(recipe):
        method = json.loads(recipe.speculative[recipe.speculative.index(SPECULATIVE_FLAG) + 1])["method"]
        return (f"speculative decoding from the recipe: {method}, the model drafting in its own forward pass "
                f"(no draft model); the output does not change. The speed above is without it (not measured).")
    if on:
        drafted, acc = drafted_tokens(recipe.speculative), accepted(recipe)
        source = "measured" if is_measured(recipe) else "assumed: this draft is not measured"
        return (f"speculative decoding from the recipe: {drafted} drafted tokens per step, ~{acc:.2f} accepted "
                f"({source}); the speed above includes it, and the output does not change. A separate draft "
                f"model is downloaded from Hugging Face when the model starts.")
    if mode == "off":
        return "speculative decoding from the recipe: off (--speculative off)."
    return (f"speculative decoding from the recipe: off, at {users:,} user{'s' if users > 1 else ''} the "
            f"step model expects no gain from it (checking the drafted tokens costs as much as they save); "
            f"--speculative on to use it anyway.")
