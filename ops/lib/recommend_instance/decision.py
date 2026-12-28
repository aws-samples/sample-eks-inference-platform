"""The decision box new-model prints first: what to deploy and what it gives.

Always the same five rows, in plain words, so an operator reads the decision
before the reasoning:

    Cost     what it costs per hour and month
    Speed    tokens per second each user gets, at the load asked for
    Users    how many users that speed holds for
    Context  how long a request can be
    GPUs     how many GPUs, how the model is split, how full they are

Warnings follow as bullets, each with what to do. These lines sit inside the
Recommendation section of --verbose (summary_parts.section); the reasoning,
tables, recipe details and the manifest follow in their own sections
(render.py).
"""

from __future__ import annotations

import math
import textwrap

from .context import AUTO_MAX_MODEL_LEN, kv_capacity_tokens
from .scaling import MIN_USABLE_TOK_S
from .throughput import per_user_tok_s

WIDTH = 100
LABEL = 10                     # width of the row labels
INDENT = 2                     # inside a section, after its rail
RAIL = 3


def _row(label: str, text: str, C: type) -> list[str]:
    """One row, wrapped at WIDTH with the continuation under the text."""
    lead = " " * INDENT + f"{C.BLUE}{label:<{LABEL}}{C.RESET}"
    wrapped = textwrap.wrap(text, width=WIDTH - RAIL - INDENT - LABEL, break_on_hyphens=False) or [""]
    return [lead + wrapped[0]] + [" " * (INDENT + LABEL) + w for w in wrapped[1:]]


def bullets(lines: list[str], C: type, tone: str = "") -> list[str]:
    out = []
    for text in lines:
        wrapped = textwrap.wrap(text, width=WIDTH - RAIL - INDENT - 2, break_on_hyphens=False) or [""]
        out.append(" " * INDENT + f"{tone}⚠ {wrapped[0]}{C.RESET}")
        out += [" " * (INDENT + 2) + f"{tone}{w}{C.RESET}" for w in wrapped[1:]]
    return out


def gpus_text(opt, need_gb: float) -> str:
    inst, n = opt.instance, opt.total_gpus
    if opt.dp_degree > 1:
        # Engines, not copies: with expert parallelism they share the experts.
        split = (f"{opt.dp_degree} engines of {n // opt.dp_degree} GPUs each "
                 f"(data x tensor parallel)")
    elif opt.pp_degree > 1:
        split = (f"the model split across {n} GPUs: {opt.tp_degree} per stage x {opt.pp_degree} stages "
                 f"(tensor x pipeline parallel)")
    elif n > 1:
        split = f"the model split across {n} GPUs (tensor parallel)"
    else:
        split = "1 GPU"
    used = f"{opt.per_gpu_need_gb:.0f} of {inst.vram_gb} GB used per GPU"
    return f"{n}x {inst.gpu} · {split} · {used}" if n > 1 else f"1x {inst.gpu} · {used}"


def context_tokens(model, vram, opt, args) -> int:
    """Tokens of KV cache one request gets on the option's deployed layout:
    each data-parallel engine holds its own share (and its own copy of the
    weights that are not split over the engines), in the KV dtype vLLM runs."""
    from .layout import weights_per_gpu_gb
    lay = opt.layout
    weights = weights_per_gpu_gb(vram.weights_gb, model, lay, opt.expert_parallel) * opt.total_gpus
    return kv_capacity_tokens(model, lay.kv_quant, opt.total_gpus * opt.instance.vram_gb,
                              weights_gb=weights, engines=max(1, lay.dp), tp=lay.tp, gpus=opt.total_gpus)


def context_text(model, vram, opt, args) -> str:
    if getattr(args, "max_model_len", None) != AUTO_MAX_MODEL_LEN:
        return f"{args.seq:,} tokens per request (--seq)"
    window = model.max_position
    held = context_tokens(model, vram, opt, args)
    sized = f"the instance is sized for an {args.seq:,}-token sequence" if str(args.seq).startswith("8") \
        else f"the instance is sized for a {args.seq:,}-token sequence"
    if held >= window:
        return f"the model's full window, {window:,} tokens per request ({sized})"
    return (f"about {held:,} of the model's {window:,} tokens per request: what the GPU memory holds; vLLM "
            f"sets the exact value at start ({sized}). More: a larger node, or --kv-quant fp8")


def _band() -> str:
    from .throughput import SPEED_UNCERTAINTY
    return f"estimated, ±{SPEED_UNCERTAINTY:.0%}"


def decision_lines(model, vram, best, args, scaling, C, *, warnings: list[str]) -> list[str]:
    """The pick, the five rows and the warnings, for the Recommendation section."""
    fleet = scaling[0] if scaling and args.target_users is not None else None
    opt = fleet.option if fleet else best
    pinned = " (pinned with --instance-type)" if getattr(args, "instance_type", None) else ""
    if fleet:
        tone, mark = (C.YELLOW, "⚠") if fleet.slo_unmet else (C.GREEN, "✓")
        verdict = " · does not reach the target" if fleet.slo_unmet else ""
        out = [f"{tone}{mark}{C.RESET} {C.BOLD}{fleet.replicas}× {opt.instance.name}{C.RESET}{pinned} — "
               f"{opt.total_gpus}× NVIDIA {opt.instance.gpu} per replica{tone}{verdict}{C.RESET}"]
    else:
        out = [f"{C.GREEN}✓{C.RESET} {C.BOLD}{opt.instance.name}{C.RESET}{pinned} — {opt.total_gpus}× NVIDIA "
               f"{opt.instance.gpu}, {opt.instance.vram_gb} GB per GPU"]
    if fleet:
        r_word = "replica" if fleet.replicas == 1 else "replicas"
        out += _row("Cost", f"${fleet.fleet_cost_usd_h:,.2f}/hr for {fleet.replicas} {r_word} "
                            f"(${opt.price_usd_h:,.2f}/hr each) · ~${fleet.fleet_monthly_usd:,.0f}/month", C)
        target = (f"target {args.target_tok_s:.0f}" if args.target_tok_s > 0
                  else f"at least {MIN_USABLE_TOK_S:.0f}, a usable speed")
        out += _row("Speed", f"~{fleet.estimated_tok_s_per_user:.0f} tok/s per user with {fleet.target_users:,} "
                             f"users ({target}; {_band()})", C)
        if fleet.replicas > 1:
            out += _row("Users", f"{fleet.target_users:,} asked · ~{math.ceil(fleet.target_users / fleet.replicas):,} "
                                 f"per replica", C)
    else:
        out += _row("Cost", f"${opt.price_usd_h:,.2f}/hr · ~${opt.price_usd_h * 730:,.0f}/month", C)
        users = max(1, args.users)
        speed = per_user_tok_s(opt.single_stream_tok_s, users, opt.step)
        who = "for one user" if users == 1 else f"per user with {users:,} users"
        out += _row("Speed", f"~{speed:.0f} tok/s {who} ({_band()})", C)
    out += _row("Context", context_text(model, vram, opt, args), C)
    out += _row("GPUs", gpus_text(opt, vram.total_gb), C)
    if warnings:
        out += bullets(warnings, C, C.YELLOW)
    return out
