"""new-model's default output for a model served across several nodes
(a MultiNodeEndpoint): the shape of summary_parts.py, the numbers of
multinode.py's layout (pipeline parallel over the nodes, tensor parallel over
each node's GPUs)."""

from __future__ import annotations

import argparse

from . import summary_parts as sp
from .catalog import dedicated_nodepool, efa_interfaces
from .context import AUTO_MAX_MODEL_LEN, kv_capacity_tokens
from .model import ModelSpec
from .multinode import (LARGE_CHECKPOINT_GIB, MultiNodeOption, build_yaml, deployed, group_step, label,
                        recipe_layout_note)
from .recipes import recipe_for
from .scaling import MIN_USABLE_TOK_S
from .throughput import per_user_tok_s
from .vram import VramEstimate


def _floor(args) -> float:
    return getattr(args, "speed_floor", 0.0) or MIN_USABLE_TOK_S


def held_tokens(model: ModelSpec, vram: VramEstimate, opt: MultiNodeOption, args) -> int:
    """Tokens of KV cache the group holds for one request."""
    lay = deployed(opt, model, args)
    return kv_capacity_tokens(model, lay.kv_quant, opt.nodes * opt.instance.total_vram_gb,
                              weights_gb=vram.weights_gb, tp=lay.tp, gpus=opt.nodes * opt.instance.num_gpus)


def speed_text(model: ModelSpec, vram: VramEstimate, opt: MultiNodeOption, args) -> str:
    from .render_summary import users_words
    step = group_step(opt, model, args)
    asked = [f"~{per_user_tok_s(0.0, args.users, step):.0f} tok/s each at {args.users:,} users"] \
        if args.users > 1 else []
    return users_words(per_user_tok_s(0.0, 1, step), _floor(args), asked)


def context_text(model: ModelSpec, vram: VramEstimate, opt: MultiNodeOption, args) -> str:
    if getattr(args, "max_model_len", None) != AUTO_MAX_MODEL_LEN:
        return f"{args.seq:,} tokens per request (--seq)"
    held = held_tokens(model, vram, opt, args)
    if held >= model.max_position:
        return f"the model's full window, {model.max_position:,} tokens per request"
    return f"up to ~{round(held, -2):,} tokens per request"


def serving_text(model: ModelSpec, opt: MultiNodeOption, forced: bool) -> str:
    why = "as asked with --nodes" if forced else "no single node holds it"
    parts = [f"vLLM multi-node over {opt.nodes} nodes ({why}; one pod per node, "
             f"{efa_interfaces(opt.instance)} EFA per node)"]
    recipe = recipe_for(model.architecture or "", model.model_id)
    if recipe is not None:
        parts.append(sp.recipe_words(recipe, model.model_id))
    return " · ".join(parts)


def weights_text(vram: VramEstimate, opt: MultiNodeOption, args) -> str:
    pool = dedicated_nodepool(opt.instance)
    if getattr(args, "stream_from_cache", False):
        where = "streamed from the S3 model cache, each node its own stages"
    else:
        where = (f"{vram.weights_gb:,.0f} GiB, downloaded from Hugging Face by every node"
                 + (" to its local NVMe" if pool == "gpu-large" else ""))
    return where + (f" · {pool} pool" if pool != "gpu-inference" else "")


def warnings(model: ModelSpec, vram: VramEstimate, opt: MultiNodeOption, args, price_src: str) -> list[str]:
    from .precision import deploy_problem
    from .render_summary import weights_warnings
    inst = opt.instance
    out = [deploy_problem(model, args.quant, args.kv_quant, short=True) or ""]
    if opt.price_usd_h > args.max_price:
        out.append(f"${opt.price_usd_h:,.2f}/hr exceeds --max-price ${args.max_price:,.2f}/hr: no group of nodes "
                   f"holds the model for less.")
    if inst.needs_capacity_block:
        out.append(f"{inst.name} needs a Capacity Block: ./platformctl capacity {inst.name} --count {opt.nodes}.")
    out.append(getattr(args, "quota_note", ""))
    out.append(recipe_layout_note(model, opt, args))
    out.append(getattr(args, "gpu_note", ""))
    out.append(getattr(args, "card_note", ""))
    out += group_warnings(model, args)
    if "⚠" in price_src:
        out.append(f"Prices are a static list, not {args.region}'s: --refresh-prices with AWS credentials.")
    if not getattr(args, "stream_from_cache", False) and dedicated_nodepool(inst) != "gpu-large" \
            and vram.weights_gb * 1.15 > LARGE_CHECKPOINT_GIB:
        out.append(f"Each node downloads the whole {vram.weights_gb:,.0f} GiB checkpoint: tfvar "
                   f"gpu_node_volume_size_gib must hold it (default 200), or ./platformctl cache-model "
                   f"{model.model_id} to stream it.")
    else:
        out += weights_warnings(model, vram, args)
    return out + [w for w in model.warnings if "multi-modal" not in w]


def group_warnings(model: ModelSpec, args) -> list[str]:
    """The pick's: on a GPU other than the recipe's (when the recipe ties the
    model to its hardware), and that all its nodes must launch at once."""
    from . import choice
    from .render_summary import pick_warning
    chosen = getattr(args, "choice", None)
    recipe = recipe_for(model.architecture or "", model.model_id)
    return [pick_warning(model, recipe, args), choice.group_warning(chosen[1]) if chosen and chosen[1] else ""]


def cheaper_line(model: ModelSpec, opt: MultiNodeOption, args, prices, C: type) -> str:
    """One node for less (a smaller precision or context): one this
    checkpoint deploys first."""
    from .render import single_node_alternatives
    found = sorted(((not ok, o.price_usd_h), flags, o, ok) for flags, o, _gb, ok
                   in single_node_alternatives(model, args, prices) if o.price_usd_h < opt.price_usd_h)
    if not found:
        return ""
    _key, flags, o, ok = found[0]
    note = "" if ok else " (needs an int4 checkpoint of this model, AWQ/GPTQ)"
    return f"cheaper: with {flags} it fits one {o.instance.name} at {sp.money(o.price_usd_h)}{note}."


def print_summary(model: ModelSpec, vram: VramEstimate, opt: MultiNodeOption, args: argparse.Namespace,
                  forced: bool, prices: dict | None, price_src: str) -> None:
    """The default output for a group of nodes."""
    from .render import _deploy_command
    from .ux import _palette, _should_use_colour
    from .render_summary import alternatives_table, load_words, options_note, sizing_tip
    C = _palette(_should_use_colour(args))
    inst = opt.instance
    origin = f", {sp.price_origin(price_src, args.region)}" if price_src else ""
    out = ["", sp.headline_line(model, args.quant, C), ""]
    pick = [f"{C.GREEN}✓{C.RESET} {C.BOLD}{opt.nodes}× {inst.name}{C.RESET} · {sp.gpus_text(inst, inst.num_gpus)} "
            f"per node · {label(deployed(opt, model, args))} · {sp.money(opt.price_usd_h)} "
            f"({sp.monthly(opt.price_usd_h)}{origin})"]
    speed = speed_text(model, vram, opt, args)
    pick += sp.detail("Speed", speed, C)
    pick += sp.detail("Context", context_text(model, vram, opt, args), C)
    pick += sp.detail("Serving", serving_text(model, opt, forced), C)
    pick += sp.detail("Weights", weights_text(vram, opt, args), C)
    warned = sp.warning_lines(warnings(model, vram, opt, args, price_src), C)
    out += sp.section("Recommendation", f"{load_words(args, None)} · {opt.nodes} nodes", pick + warned, C)
    table, common, rows = alternatives_table(args, C)
    if table:
        out += [""] + sp.section("Options", options_note(args, model, rows, common), table, C)
    tips = [sizing_tip(args), "" if forced else cheaper_line(model, opt, args, prices, C)]
    tips = [t for t in tips if t]
    if tips:
        out.append("")
        for t in tips:
            out += sp.tip(t, C)
    _name, path, body, _ = build_yaml(model, vram, opt, args)
    summary = sp.summary_line([f"{opt.nodes}× {inst.name}", sp.money(opt.price_usd_h),
                               speed.split(" · ")[0].split(" (")[0]], sp.warning_count(warned), C)
    out += sp.ending(summary, _deploy_command(args, model.model_id), args, C, (path, body),
                     placement=sp.placement_note("MultiNodeEndpoint", inst.name, True, opt.nodes))
    sp.print_lines(out)
