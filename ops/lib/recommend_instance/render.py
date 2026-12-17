"""Presentation: human-readable report and machine-readable JSON output."""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import sys
import textwrap

from .catalog import CATALOG_PRICING_REGION, TIME_SLICE_REPLICAS, dedicated_nodepool, nodepool_refusal, region_offers
from .model import ModelSpec
from .precision import FIELD_FLAGS, deploy_problem, serving_fields, suggest_quant_trials
from .cache import STREAM_ADVICE_MIN_GIB, extra_env_lines, with_platform_env
from .decision import decision_lines
from . import cpu, speculative
from .context import AUTO_MAX_MODEL_LEN
from .recipes import (EXPERT_PARALLEL_FLAG, REASONING_PARSER_FLAG, Disaggregated, Layout, flag_names,
                      gpu_name, layout_extra_args, recipe_env, recipe_extra_args, recipe_for)
from .paths import KIND_DIR, is_valid_hf_model_id, is_valid_model_name
from .recommend import Option, find_options
from .scaling import ScalingRecommendation, compute_scaling
from .throughput import SPEED_UNCERTAINTY, per_user_tok_s
from .ux import _bar, _fmt_monthly, _palette, _should_use_colour
from .vram import VramEstimate, estimate_vram


# --------------------------------------------------------------------------- #
# Presentation                                                                #
# --------------------------------------------------------------------------- #

def _fmt_params(p: int) -> str:
    if p >= 1e12:
        return f"{p/1e12:.2f}T"
    if p >= 1e9:
        return f"{p/1e9:.2f}B"
    if p >= 1e6:
        return f"{p/1e6:.1f}M"
    return str(p)


def _no_price_flag(region: str) -> str:
    """Flag for a type the Pricing API has no price for in `region`."""
    return f"no price in {region} — may not be offered there"


def _mode_line(args: argparse.Namespace) -> str:
    """One-line summary of what mode the recommender is running in."""
    if args.target_users is not None:
        slo_part = (
            f"@ {args.target_tok_s:.0f} tok/s/user SLO"
            if args.target_tok_s > 0 else "no SLO"
        )
        return f"fleet sizing for {args.target_users} users {slo_part}"
    if args.tp is not None:
        return f"cheapest fit for {args.users} users, TP={args.tp} pinned"
    if args.users > 1:
        slo = f", {args.target_tok_s:.0f} tok/s SLO" if args.target_tok_s > 0 else ""
        return f"single instance for {args.users} users{slo}"
    return "cheapest fit (1 user)"


def _next_steps_tips(
    args:    argparse.Namespace,
    best:    "Option | None",
    scaling: "list[ScalingRecommendation] | None",
) -> list[str]:
    """Tips for what the command did not set: how to size for a load, the
    workload presets, sharing a GPU."""
    from .render_summary import sizing_tip
    tips = [sizing_tip(args)]
    if not args.workload:
        tips.append("workload presets size for a typical load: --workload chat | rag | code | summarization | batch")
    if best is not None and best.shared_eligible and best.total_gpus == 1 and not scaling:
        tips.append(f"up to {TIME_SLICE_REPLICAS} models can share one GPU: add 'shared: true' to the manifest "
                    f"({TIME_SLICE_REPLICAS}× less per model)")
    return [t for t in tips if t]


def _explain_recommendation(
    best: "Option",
    all_opts: list["Option"],
    args: argparse.Namespace,
    model: ModelSpec,
    scaling: "list[ScalingRecommendation] | None" = None,
) -> str:
    """Why this pick, in one or two sentences, and the next option worth
    knowing about (the box above already gives cost, speed and memory)."""
    if best is None:
        return ""
    fleet = scaling[0] if scaling and args.target_users is not None else None
    if fleet:
        target = (f"{args.target_tok_s:.0f} tok/s" if args.target_tok_s > 0 else "a usable speed")
        why = f"the cheapest fleet that gives every user {target}."
        nxt = next((f for f in scaling[1:] if f.option.instance.name != fleet.option.instance.name
                    and not f.slo_unmet), None)
        if nxt:
            why += (f" Next: {nxt.replicas}× {nxt.option.instance.name}, ${nxt.fleet_cost_usd_h:,.2f}/hr "
                    f"(+{100 * (nxt.fleet_cost_usd_h / fleet.fleet_cost_usd_h - 1):.0f}%).")
        return why[0].upper() + why[1:]
    users = max(1, args.users)
    speed = per_user_tok_s(best.single_stream_tok_s, users, best.step)
    floor = getattr(args, "speed_floor", 0.0) or 0.0
    why = ("The cheapest type that holds the model" + (" at a usable speed." if floor else "."))
    chosen = getattr(args, "choice", None)
    if chosen and chosen[2] and chosen[1] is not None and chosen[1].closeness is not None:
        # The recipe ties the model to its GPUs (choice.pins_hardware).
        from . import choice
        recipe = recipe_for(model.architecture or "", model.model_id)
        names = choice._and(g.split()[0] for g in choice.recipe_gpus(recipe))
        why = (f"The cheapest of the GPUs the model's recipe was published for ({names}) that holds it at a "
               f"usable speed." if chosen[1].closeness == choice.RECIPE_GPU else
               f"None of the GPUs the model's recipe was published for ({names}) is available here: the closest "
               f"that holds it at a usable speed.")
    elif floor and best is not all_opts[0]:
        cheap = all_opts[0]
        why = (f"The cheapest type that gives a usable speed: {cheap.instance.name} costs less but gives "
               f"~{per_user_tok_s(cheap.single_stream_tok_s, users, cheap.step):.0f} tok/s.")
    faster = next((o for o in all_opts if o.price_usd_h > best.price_usd_h
                   and per_user_tok_s(o.single_stream_tok_s, users, o.step) >= 1.5 * speed), None)
    if faster and faster.price_usd_h <= 2 * best.price_usd_h:
        f_speed = per_user_tok_s(faster.single_stream_tok_s, users, faster.step)
        why += (f" Faster: {faster.instance.name}, ~{f_speed:.0f} tok/s for "
                f"${faster.price_usd_h - best.price_usd_h:,.2f}/hr more "
                f"(+{100 * (faster.price_usd_h / best.price_usd_h - 1):.0f}%).")
    return why

def _diagnose_no_fit(
    model: ModelSpec,
    args:  argparse.Namespace,
    prices: dict[str, float | None] | None,
    C:     type,
) -> None:
    """Explain WHY nothing fits and, crucially, what config WOULD — so the user
    gets a concrete re-run instead of a dead end. `best is None` means no
    instance can hold the model at all (VRAM/host-RAM), independent of price."""
    from .catalog import INSTANCES
    from .multinode import MAX_NODES

    prices = prices or {}
    need = estimate_vram(model, args.quant, args.kv_quant, args.seq, args.batch, 1,
                         avg_context_len=args.avg_context).total_gb
    offered = [i for i in INSTANCES if region_offers(i)]
    if not offered:
        print(f"\n  {C.YELLOW}{args.region} offers none of the catalog's GPU instance types. "
              f"Pick another region (--region, or the environment's region in its tfvars).{C.RESET}")
        return
    largest = max(offered, key=lambda i: i.vram_gb * i.num_gpus)
    largest_total = largest.vram_gb * largest.num_gpus

    tags = []
    if any("multi-modal" in w for w in model.warnings):
        tags.append("multi-modal")
    if model.is_moe:
        tags.append(f"MoE {model.num_experts}E")
    tag_str = f" ({', '.join(tags)})" if tags else ""

    print(f"\n  {C.BOLD}Model:{C.RESET} {model.model_id} — "
          f"{_fmt_params(model.params)} params{tag_str}, {model.num_layers} layers")
    stored = (", as stored in the checkpoint" if model.checkpoint_quant_method else "")
    print(f"  {C.BOLD}Needs:{C.RESET} {need:,.0f} GB VRAM "
          f"({C.CYAN}{args.quant}{C.RESET} weights{stored}, {args.seq:,}-token context)")
    gap = need - largest_total
    largest_line = (f"  {C.BOLD}Largest node:{C.RESET} {largest.name} — "
                    f"{largest.num_gpus}× {largest.gpu} = {largest_total:,.0f} GB")
    if gap > 0:
        print(f"{largest_line}  {C.RED}→ short by ~{gap:,.0f} GB{C.RESET}")
    else:
        print(f"{largest_line}  {C.YELLOW}→ has room; blocked by host RAM or "
              f"a parallelism constraint{C.RESET}")
    print(f"  {C.DIM}No single node holds it, and no group of up to {MAX_NODES} nodes with EFA "
          f"(MultiNodeEndpoint) either. " + ("Pick a smaller checkpoint." if model.checkpoint_quant_method
                                             else "Use a smaller precision or a smaller checkpoint.") + f"{C.RESET}")

    shown = single_node_alternatives(model, args, prices)

    if shown:
        print_alternatives(shown, model, C, heading="What would fit:")
    else:
        print(f"\n  {C.YELLOW}{'As stored' if model.checkpoint_quant_method else 'Even int4'} "
              f"on the largest node ({largest_total:,.0f} GB) can't hold this model, nor a group of up to "
              f"4 nodes.{C.RESET} Point at a smaller or an already-quantized checkpoint.")
    print()


def single_node_alternatives(model: ModelSpec, args: argparse.Namespace,
                             prices: dict[str, float | None] | None) -> list[tuple[str, "Option", float, bool]]:
    """Smaller precisions and a shorter context that make the model fit one
    node: (flags, cheapest option, GiB needed, deployable from this checkpoint)."""
    prices = prices or {}
    # What WOULD fit — try the highest-leverage knobs and report the cheapest
    # fitting instance for each (ignoring the price ceiling: fit first).
    def _fits(quant: str, seq: int):
        v = estimate_vram(model, quant, args.kv_quant, seq, args.batch, 1,
                          avg_context_len=min(args.avg_context or seq // 4, seq))
        opts = find_options(
            total_need_gb=v.total_gb, num_heads=model.num_heads, tp_pin=None,
            require_in_cluster=args.in_cluster_only, safety_margin=args.safety_margin,
            prices=prices, max_price=1e12, model=model, weight_q=quant,
            kv_q=args.kv_quant, users=1,
        )
        return (opts[0] if opts else None), v.total_gb

    # (flags, quant, seq, deployable from this checkpoint). No precision is
    # suggested for a checkpoint that is already quantized: vLLM serves it as
    # stored. A shorter context is always worth a try.
    trials: list[tuple[str, str, int, bool]] = [
        (flag, quant, args.seq, ok) for flag, quant, ok in suggest_quant_trials(model, args.quant)]
    if args.seq > 4096:
        trials += [(f"{flag} --seq 4096", quant, 4096, ok) for flag, quant, ok in suggest_quant_trials(model, args.quant)]
        trials.append(("--seq 4096", args.quant, 4096, True))

    shown: list[tuple[str, "Option", float, bool]] = []
    for flags, quant, seq, ok in trials:
        opt, gb = _fits(quant, seq)
        if opt is not None:
            shown.append((flags, opt, gb, ok))
    return shown


def print_alternatives(shown: list[tuple[str, "Option", float, bool]], model: ModelSpec, C: type,
                       heading: str) -> None:
    """The single-node alternatives, and the flag to re-run with."""
    print(f"\n  {C.BOLD}{heading}{C.RESET}")
    for flags, o, gb, ok in shown:
        strat = f", {o.parallelism_label}" if o.parallelism_label else ""
        note = "" if ok else f"  {C.YELLOW}(needs an int4 checkpoint of this model, e.g. AWQ/GPTQ){C.RESET}"
        print(f"    {C.GREEN}✓{C.RESET} {flags:<26} {C.DIM}→{C.RESET} {gb:,.0f} GB "
              f"{C.DIM}→{C.RESET} {o.instance.name} "
              f"({o.total_gpus}× {o.instance.gpu}{strat})  "
              f"{C.BOLD}${o.price_usd_h:.2f}/hr{C.RESET}{note}")
    deployable = next((flags for flags, _o, _gb, ok in shown if ok), None)
    if deployable:
        print(f"\n  {C.BOLD}Re-run:{C.RESET} {C.CYAN}./platformctl new-model "
              f"{model.model_id} {deployable}{C.RESET}")
    else:
        print(f"\n  {C.BOLD}Next:{C.RESET} find an int4 checkpoint of this model (AWQ/GPTQ) "
              f"and run new-model on it.")


def int4_alternative(model: ModelSpec, best: "Option", args: argparse.Namespace,
                     prices: dict[str, float | None] | None) -> "Option | None":
    """The cheapest type an int4 checkpoint of the model fits, when it costs
    less than `best`; None when the weights are already int4-class or int4
    would not change the price, so no saving is claimed that does not exist."""
    if args.quant not in ("bf16", "fp16", "fp32") or model.checkpoint_quant_method:
        return None
    v = estimate_vram(model, "int4", args.kv_quant, args.seq, args.batch, 1,
                      avg_context_len=args.avg_context)
    opts = find_options(
        total_need_gb=v.total_gb, num_heads=model.num_heads, tp_pin=None,
        require_in_cluster=args.in_cluster_only, safety_margin=args.safety_margin,
        prices=prices or {}, max_price=1e12, model=model, weight_q="int4",
        kv_q=args.kv_quant, users=1,
    )
    if not opts or opts[0].price_usd_h >= best.price_usd_h - 1e-6:
        return None   # int4 lands on the same/pricier GPU — no real saving
    return opts[0]


def _int4_savings_hint(
    model: ModelSpec,
    best:  "Option",
    args:  argparse.Namespace,
    prices: dict[str, float | None] | None,
    C:     type,
) -> str | None:
    """If switching to int4 would let a *cheaper* instance host the model, return
    a concrete one-liner (instance + price + % saved). Returns None when the user
    is already on int4-class weights or int4 wouldn't change the instance — so we
    never claim savings that don't exist."""
    alt = int4_alternative(model, best, args, prices)
    if alt is None:
        return None
    save_pct = (best.price_usd_h - alt.price_usd_h) / best.price_usd_h * 100
    saved_mo = _fmt_monthly(best.price_usd_h - alt.price_usd_h)
    same_gpu = alt.instance.name == best.instance.name
    where = "on the same GPU" if same_gpu else f"on {alt.instance.name} ({alt.instance.gpu})"
    return (f"an int4 checkpoint of this model (AWQ or GPTQ, often on Hugging Face as <model>-AWQ) "
            f"fits {where} at ${alt.price_usd_h:.2f}/hr, {save_pct:.0f}% less (~{saved_mo}/month), "
            f"for ~1-2% quality on benchmarks. Run new-model with that checkpoint's id.")


HF_TOKEN_PLACEHOLDER = "<your-hf-token>"


# Flags that change only what is printed, not what is deployed: the command
# printed to deploy (or to try a tip) leaves them out.
DISPLAY_FLAGS = frozenset({"--show-manifest", "--verbose"})


def _deploy_command(args: argparse.Namespace, model_id: str) -> str:
    """The arguments of the command that deploys what this preview shows: the
    ones the preview was run with, so no option can be lost on the way. A
    Hugging Face token is replaced by a placeholder; it must not be printed."""
    given = list(getattr(args, "argv", None) or [model_id])
    shown: list[str] = []
    skip_value = False
    for word in given:
        if skip_value:
            shown.append(HF_TOKEN_PLACEHOLDER)
            skip_value = False
        elif word == "--hf-token":
            shown.append(word)
            skip_value = True
        elif word.startswith("--hf-token="):
            shown.append(f"--hf-token={HF_TOKEN_PLACEHOLDER}")
        elif word not in DISPLAY_FLAGS:
            shown.append(word)
    return shlex.join(shown)


def print_human(
    model:       ModelSpec,
    vram:        VramEstimate,
    opts:        list[Option],
    best:        Option | None,
    args:        argparse.Namespace,
    price_src:   str,
    scaling:     list[ScalingRecommendation] | None = None,
    prices:      dict[str, float | None] | None = None,
) -> None:
    if not getattr(args, "verbose", False):
        from .render_summary import print_summary
        print_summary(model, vram, opts, best, args, price_src, scaling, prices)
        return
    C      = _palette(_should_use_colour(args))
    if best is None:
        print(f"\n  {C.RED}✗ No catalog instance fits {model.model_id} as configured.{C.RESET}")
        _diagnose_no_fit(model, args, prices, C)
        return
    from . import summary_parts as sp
    from .render_summary import load_words, pick_line, short_cost, short_speed, tier_tips
    fleet_best = scaling[0] if scaling else None
    is_fleet_mode = args.target_users is not None and fleet_best is not None
    fleet = scaling if is_fleet_mode else None
    banner_opt = fleet_best.option if is_fleet_mode else best
    tier = pick_tier(args, best, scaling)
    kind = resolve_kind(tier, args, scaling)
    name, yaml_path, yaml_body, _msg = build_endpoint_yaml(kind, model, vram, best, args, scaling)

    out = ["", sp.headline_line(model, args.quant, C), ""]

    # The decision: the pick, its rows and warnings, why, and the MoE note.
    warned = _decision_warnings(best, banner_opt, args)
    rec = decision_lines(model, vram, best, args, scaling, C, warnings=warned)
    rationale = None if getattr(args, "instance_type", None) else _explain_recommendation(best, opts, args, model, scaling)
    notes = []
    if rationale:
        notes.append(f"Why: {rationale}")
    if model.is_moe and model.num_experts:
        active = model.active_params or int(model.params * (model.active_experts or 0) / model.num_experts)
        notes.append(f"Mixture of experts ({model.num_experts} experts, {model.active_experts} per token): all "
                     f"{_fmt_params(model.params)} parameters sit in GPU memory, each token reads ~{_fmt_params(active)}.")
    if getattr(args, "_preset_applied", None):
        notes.append(f"Workload preset '{args.workload}' applied: {', '.join(args._preset_applied)}")
    for text in notes:
        rec += [f"  {C.DIM}{ln}{C.RESET}" for ln in textwrap.wrap(text, width=sp.WIDTH - sp.RAIL - 2)]
    out += sp.section("Recommendation", load_words(args, fleet), rec, C)

    # The model and the memory it needs.
    gqa = f"GQA {model.num_kv_heads}KV/{model.num_heads}Q" \
          if model.num_kv_heads and model.num_kv_heads != model.num_heads else \
          f"MHA {model.num_heads} heads"
    mem = [f"{C.DIM}GPU memory it needs, before it is split over the GPUs:{C.RESET}"]
    total = vram.total_gb or 1e-9
    for label, gb in (("weights", vram.weights_gb), ("kv-cache", vram.kv_cache_gb),
                      ("activations", vram.activations_gb), ("overhead", vram.overhead_gb)):
        mem.append(f"{label:<12}{_bar(gb, total, 24)}  {gb:>7.2f} GB  ({100.0 * gb / total:>4.1f}%)")
    mem.append(f"{C.BOLD}{'total':<12}{_bar(total, total, 24)}  {total:>7.2f} GB{C.RESET}")
    if "⚠" in price_src:
        mem.append(f"{C.YELLOW}⚠ Pricing fallback: catalog prices may not reflect {args.region}. Use "
                   f"--refresh-prices with valid AWS credentials for accurate pricing.{C.RESET}")
    mem += [f"{C.YELLOW}⚠{C.RESET} {w}" for w in model.warnings]
    out += [""] + sp.section("Model", f"{_fmt_params(model.params)} parameters, {model.num_layers} layers, {gqa} · "
                                      f"weights {args.quant} · KV cache {args.kv_quant}", mem, C)

    # The options, or the fleets that serve the users asked.
    footnote = (f"{C.DIM}estimates ±{SPEED_UNCERTAINTY:.0%}: validate with `vllm bench serve` · "
                f"monthly = hourly × 730 h · prices: {price_src}{C.RESET}")
    from .render_summary import alternatives_table, options_note
    table, common, rows = alternatives_table(args, C, shown=banner_opt, everything=True)
    if table and is_fleet_mode:
        target = (f"{args.target_tok_s:.0f} tok/s or more each" if args.target_tok_s > 0 else "a usable speed each")
        headroom = 100 - round(args.utilization * 100)
        note = f"{args.target_users:,} users, {target}" + (f" · {headroom}% headroom for bursts" if headroom > 0 else "")
        out += [""] + sp.section("Fleet options", note, table + [footnote], C)
    elif table:
        out += [""] + sp.section("Options", options_note(args, model, rows, common), table + [footnote], C)
    else:
        out += ["", footnote]

    # How it is served: the tier, the recipe and what the manifest sets.
    serving = _captured(_print_serving, model, vram, best, args, C, scaling)
    out += [""] + sp.section("Serving", f"{kind} · {_tier_reason(kind, args)}", _wrapped(_dedent(serving, 2)), C)

    # What to try: other tiers, a cheaper fleet or checkpoint, how to size for a load.
    tips = tier_tips(model, banner_opt, args, kind)
    if is_fleet_mode and prices is not None and fleet_best is not None:
        tips += _cost_lever_tips(args, model, fleet_best, prices)
    elif not is_fleet_mode:
        hint = _int4_savings_hint(model, best, args, prices, C)
        if hint:
            tips.append(f"cheaper: {hint}")
    tips += _next_steps_tips(args, best, scaling)
    tips = [t for t in tips if t]
    if tips:
        out.append("")
        for t in tips:
            out += sp.tip(t, C)

    # The decision in one line, then the manifest (--verbose shows everything) and the command.
    pick_name = pick_line(banner_opt, kind, args, fleet, price_src, _palette(False)).split(" · ")[0][2:]
    out += ["", sp.summary_line([pick_name, short_cost(banner_opt, kind, args, fleet),
                                 short_speed(banner_opt, vram, args, kind, fleet)], len(warned), C)]
    placement = sp.placement_note(kind, banner_opt.instance.name, bool(getattr(args, "instance_type", None))
                                  and kind == "VLLMEndpoint")
    if not getattr(args, "deploy", False):
        out += [""] + sp.manifest_block(yaml_path, yaml_body, C)
        out += [""] + sp.next_lines(_deploy_command(args, model.model_id), C, manifest_shown=True, verbose_hint="",
                                    placement=placement)
        out.append(f"        {C.DIM}remove it later: ./platformctl new-model --undeploy {name}{C.RESET}")
    elif placement:
        out += [""] + [f"        {C.DIM}{ln}{C.RESET}" for ln in textwrap.wrap(placement, width=sp.WIDTH - 8)]
    sp.print_lines(out)


def _captured(fn, *a, **k) -> list[str]:
    """What `fn` prints, as lines (the colours are those of the palette passed in)."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*a, **k)
    return buf.getvalue().splitlines()


_LEAD = re.compile(r"^((?:\x1b\[[0-9;]*m)*)( *)")


def _dedent(lines: list[str], n: int) -> list[str]:
    """Take up to `n` leading spaces off each line, after any colour codes;
    drop blank lines at the start."""
    out = []
    for ln in lines:
        m = _LEAD.match(ln)
        codes, spaces = m.group(1), m.group(2)
        out.append(codes + spaces[n:] + ln[m.end():])
    while out and not _ANSI_STRIP.sub("", out[0]).strip():
        out.pop(0)
    return out


_ANSI_STRIP = re.compile(r"\x1b\[[0-9;]*m")


def _wrapped(lines: list[str]) -> list[str]:
    """Lines of one colour each, wrapped to fit a section, the continuation
    two spaces further in."""
    from .summary_parts import RAIL, WIDTH
    out = []
    for ln in lines:
        m = _LEAD.match(ln)
        codes, indent = m.group(1), m.group(2)
        text = _ANSI_STRIP.sub("", ln[m.end():])
        if len(indent) + len(text) <= WIDTH - RAIL:
            out.append(ln)
            continue
        reset = "\x1b[0m" if codes else ""
        parts = textwrap.wrap(text, width=WIDTH - RAIL - len(indent), break_on_hyphens=False,
                              subsequent_indent="  ") or [""]
        out += [f"{codes}{indent}{p}{reset}" for p in parts]
    return out


def _price_words(src: str) -> str:
    """'cache (eu-north-1)' -> 'AWS price list, eu-north-1 (cached)'."""
    if src.startswith("cache (") and src.endswith(")"):
        return f"AWS price list, {src[7:-1]} (cached)"
    return src


def _decision_warnings(best: Option, banner_opt: Option, args: argparse.Namespace) -> list[str]:
    """What the operator should know about the pick, each with what to do."""
    out: list[str] = []
    if best.quant_warning:
        out.append(f"{best.quant_warning}")
    if banner_opt.instance.needs_capacity_block:
        out.append(f"{banner_opt.instance.name} has no practical on-demand pool: reserve one (EC2 → Capacity "
                   f"Blocks for ML, ./platformctl capacity {banner_opt.instance.name}), then set "
                   f'gpu_capacity_reservation_ids = ["cr-..."] in your tfvars and re-apply the cluster stage.')
    if banner_opt.over_price_ceiling:
        out.append(f"${banner_opt.price_usd_h:,.2f}/hr exceeds --max-price ${args.max_price:,.2f}/hr: nothing cheaper fits.")
    if banner_opt.no_regional_price:
        out.append(f"{banner_opt.instance.name}: {_no_price_flag(args.region)} (${banner_opt.price_usd_h:.2f}/hr is "
                   f"the {CATALOG_PRICING_REGION} price). Check that {args.region} offers it before you deploy.")
    if not banner_opt.in_cluster:
        out.append(f"{banner_opt.instance.name} cannot be launched by this cluster (the gpu-inference NodePool "
                   f"requires {nodepool_refusal(banner_opt.instance, 'gpu-inference')}) and no type it allows "
                   f"fits: the pod would stay Pending.")
    if getattr(args, "quota_note", ""):
        out.append(args.quota_note)
    return out


def _compute_alt_fleet_cost(
    model:          ModelSpec,
    weight_q:       str,
    kv_q:           str,
    seq_len:        int,
    avg_context:    int,
    target_users:   int,
    target_tok_s:   float,
    utilization:    float,
    safety_margin:  float,
    prices:         dict[str, float | None],
    max_price:      float,
    num_heads:      int,
) -> "ScalingRecommendation | None":
    """Compute the cheapest fleet for an alternative parameter set.

    Used by the cost-lever feature to show 'what if I switched to int4?' or
    'what if I lowered the SLO?' impact in actual dollars.
    """
    vram_alt = estimate_vram(
        model, weight_q, kv_q, seq_len, batch_size=1,
        users=1, avg_context_len=avg_context,
    )
    opts_alt = find_options(
        total_need_gb=vram_alt.total_gb,
        num_heads=num_heads,
        tp_pin=None,
        require_in_cluster=False,
        safety_margin=safety_margin,
        prices=prices,
        max_price=max_price,
        model=model,
        weight_q=weight_q,
        kv_q=kv_q,
        users=1,
    )
    if not opts_alt:
        return None
    scaling_alt = compute_scaling(
        opts=opts_alt,
        vram=vram_alt,
        target_users=target_users,
        utilization_factor=utilization,
        safety_margin=safety_margin,
        target_tok_s=target_tok_s,
    )
    if not scaling_alt:
        return None
    # Pick the first non-SLO-unmet option
    for s in scaling_alt:
        if not s.slo_unmet:
            return s
    return scaling_alt[0]


def _cost_lever_tips(
    args:        argparse.Namespace,
    model:       ModelSpec,
    fleet_best:  "ScalingRecommendation",
    prices:      dict[str, float | None],
) -> list[str]:
    """Print 'what if?' alternatives showing how cost changes with knob tweaks.

    Only runs in fleet mode. Computes 2-3 alternative fleet configurations
    by re-evaluating with one parameter tweaked at a time, showing the user
    where the cost-quality / cost-latency / cost-context trade-offs are.
    """
    base_cost = fleet_best.fleet_cost_usd_h
    levers: list[tuple[str, float, str, str]] = []   # (label, alt_cost, alt_instance, note)

    common_kwargs = dict(
        model=model,
        kv_q=args.kv_quant,
        seq_len=args.seq,
        target_users=args.target_users,
        utilization=args.utilization,
        safety_margin=args.safety_margin,
        prices=prices,
        max_price=999999.0,  # cost levers explore all options regardless of user's ceiling
        num_heads=model.num_heads,
    )

    avg_ctx = args.avg_context if args.avg_context else min(1024, args.seq)

    # Lever 1: switch to int4 (only suggest if not already int4-class)
    if args.quant in ("bf16", "fp16", "fp32") and not model.checkpoint_quant_method:
        alt = _compute_alt_fleet_cost(
            weight_q="int4",
            avg_context=avg_ctx,
            target_tok_s=args.target_tok_s,
            **common_kwargs,
        )
        if alt is not None:
            levers.append(("--quant int4", alt.fleet_cost_usd_h,
                           f"{alt.replicas}× {alt.option.instance.name}",
                           "needs an int4 checkpoint; 1-2% quality loss on benchmarks"))

    # Lever 2: relax SLO by 40%
    if args.target_tok_s >= 10:
        new_slo = round(args.target_tok_s * 0.6)
        alt = _compute_alt_fleet_cost(
            weight_q=args.quant,
            avg_context=avg_ctx,
            target_tok_s=float(new_slo),
            **common_kwargs,
        )
        if alt is not None and alt.fleet_cost_usd_h < base_cost:
            levers.append((f"--target-tok-s {new_slo}", alt.fleet_cost_usd_h,
                           f"{alt.replicas}× {alt.option.instance.name}",
                           "lower per-user latency target"))

    # Lever 3: cap context at 256 (if not already short)
    if avg_ctx > 256:
        alt = _compute_alt_fleet_cost(
            weight_q=args.quant,
            avg_context=256,
            target_tok_s=args.target_tok_s,
            **common_kwargs,
        )
        if alt is not None and alt.fleet_cost_usd_h < base_cost:
            levers.append(("--avg-context 256", alt.fleet_cost_usd_h,
                           f"{alt.replicas}× {alt.option.instance.name}",
                           "for short Q&A workloads"))

    tips = []
    for label, alt_cost, alt_instance, note in levers:
        delta = (alt_cost - base_cost) / base_cost * 100
        sign = "+" if delta > 0 else ""
        inst_note = f" on {alt_instance}" if alt_instance else ""
        tips.append(f"cost lever {label}: ~${alt_cost * 730:,.0f}/mo ({sign}{delta:.0f}%{inst_note}), {note}")
    return tips


def model_name_from_id(model_id: str) -> str:
    """Derive the kebab-case name used as the YAML filename, metadata.name, and
    LiteLLM model name. Single source of truth for deploy + undeploy."""
    return model_id.split("/")[-1].lower().replace(".", "-").replace("_", "-")


# --------------------------------------------------------------------------- #
# Serving-tier selection + per-kind manifest rendering                         #
# --------------------------------------------------------------------------- #
#
# Each tier is a different KRO CRD in front of the SAME vLLM engine, so the
# sizing math is identical — only the emitted manifest (kind, a few field
# names, target directory) differs.
TIER_KIND = {"vllm": "VLLMEndpoint", "llm-d": "LLMDEndpoint",
             "llm-d-disagg": "LLMDDisaggEndpoint"}
# KIND_DIR (which directory each kind's manifest is written to) is imported from
# .paths — the single source of truth shared with gitops.py's --undeploy search.
# Workload -> llm-d EPP routing profile (LLMDEndpoint.spec.routingProfile).
# Shared-prefix / multi-turn workloads win most from prefix+KV-aware routing;
# high-volume independent workloads want queue (load) balancing.
ROUTING_PROFILE_BY_WORKLOAD = {
    "chat": "prefix", "rag": "prefix", "code": "prefix",
    "summarization": "throughput", "batch": "throughput",
}


def pick_tier(args, best, scaling) -> str:
    """The serving tier: the user's explicit choice, else the simple default.

    auto is VLLMEndpoint for every model that fits one node (a fixed replica
    count when --users asks for a fleet). llm-d is the scale-out/scale-to-zero
    tier, and llm-d-disagg the recipe-backed prefill/decode tier; both are
    chosen explicitly. Pipeline parallelism forces vLLM."""
    t = (getattr(args, "tier", "auto") or "auto")
    if t != "auto":
        return t
    if getattr(args, "min_replicas", None) is not None:
        return "llm-d"   # --min-replicas (scale to zero) exists on the llm-d tier only
    return "vllm"


def pick_routing_profile(args) -> str:
    """llm-d routing profile from the workload preset (default: balanced)."""
    return ROUTING_PROFILE_BY_WORKLOAD.get(getattr(args, "workload", None) or "", "balanced")


# Fraction of round-robin replicas an llm-d fleet needs to hit the same SLO:
# KV/prefix-aware routing raises the cache hit rate and load-aware routing avoids
# hot replicas, so a shared-prefix workload needs fewer. Conservative first-order
# estimate (like the throughput model's ±25%) — validate with `vllm bench serve`.
ROUTING_EFFICIENCY = {"prefix": 0.75, "throughput": 0.90, "latency": 0.85, "balanced": 0.85}


# A cold start from zero: a GPU node (Karpenter), the image, the weights, the
# engine (CUDA graphs, KV cache). Measured on 2026-12-05: Ergo's 583 GiB streamed
# from the S3 cache in 693 s (~0.85 GiB/s) and served ~3.5 min later; a copy from
# Hugging Face ran at ~0.15 GiB/s. The llm-d router holds a request at most
# COLD_START_MAX_S (its proxy gives up after 1,000 s).
COLD_START_NODE_S, COLD_START_IMAGE_S, COLD_START_ENGINE_S = 120, 180, 210
STREAM_GIB_S, DOWNLOAD_GIB_S = 0.85, 0.15
COLD_START_MIN_S, COLD_START_MAX_S = 600, 900
SCALE_TO_ZERO_MIN_S = 600   # the LLMDEndpoint default idle time before the last replica stops


def cold_start_seconds(weights_gib: float, streamed: bool) -> int:
    """Seconds from a request at zero replicas to the model serving it."""
    load = weights_gib / (STREAM_GIB_S if streamed else DOWNLOAD_GIB_S)
    return int(COLD_START_NODE_S + COLD_START_IMAGE_S + load + COLD_START_ENGINE_S)


def scale_to_zero_after(weights_gib: float, streamed: bool) -> int:
    """scaleToZeroAfterSeconds: at least the expected cold start with a
    quarter's margin, in whole minutes, and never under the 600 s default.
    KEDA may stop a new model that long after it is created
    (initialCooldownPeriod), whether or not it has loaded: with less, a model
    that loads slowly and gets no request meanwhile is stopped before it ever
    served (Ergo, ~20 min to load, was stopped at 10 min on 2026-12-05)."""
    want = math.ceil(cold_start_seconds(weights_gib, streamed) * 1.25 / 60) * 60
    return max(SCALE_TO_ZERO_MIN_S, want)


def cold_start_timeout(weights_gib: float, streamed: bool) -> int:
    """coldStartTimeoutSeconds: the expected cold start with a quarter's margin,
    in 30 s steps, within the router's limits."""
    want = math.ceil(cold_start_seconds(weights_gib, streamed) * 1.25 / 30) * 30
    return max(COLD_START_MIN_S, min(COLD_START_MAX_S, want))


def llmd_replicas(min_replicas: int, profile: str) -> int:
    """Replica count for an llm-d fleet after applying routing efficiency."""
    return max(2, math.ceil(min_replicas * ROUTING_EFFICIENCY.get(profile, 0.85)))


def llmd_replica_range(args, scaling) -> tuple[int, int]:
    """(minReplicas, maxReplicas) of an LLMDEndpoint: the peak sized for the
    target load (with the routing efficiency), the floor 1 or --min-replicas."""
    base = scaling[0].replicas if scaling else 1
    peak = llmd_replicas(base, pick_routing_profile(args)) if scaling else max(2, base)
    floor = getattr(args, "min_replicas", None)
    floor = 1 if floor is None else floor
    return floor, max(peak, floor, 1)


def disagg_maxima(args, scaling) -> tuple[int, int]:
    """(prefillMaxReplicas, decodeMaxReplicas) of an LLMDDisaggEndpoint: decode
    holds the sessions, so it gets about two thirds."""
    total = llmd_replicas(scaling[0].replicas, pick_routing_profile(args)) if scaling else 3
    decode_max = max(1, math.ceil(total * 0.66))
    return max(1, total - decode_max), decode_max


# Long prompts make prefill (compute-bound) contend with decode (bandwidth-bound)
# on the same replicas, hurting TTFT. Prefill/decode disaggregation splits them
# into separate pools. The operator asks for it with --tier llm-d-disagg; it is
# not chosen automatically (the recipe must provide the two pools' settings).


# Heterogeneous prefill/decode nodepools only pay off at scale: a large model
# whose decode fleet is big enough to justify matching hardware to each phase's
# bottleneck (prefill→compute, decode→bandwidth) and to absorb the cross-node
# KV-transfer hop. Below this, both pools stay on the shared gpu-inference pool.
PD_SPLIT_MIN_PARAMS = 30_000_000_000


def disagg_context(args) -> int:
    """Typical per-request context used for the disaggregation decision."""
    return getattr(args, "avg_context", None) or (getattr(args, "seq", 0) // 4)


def resolve_kind(tier: str, args, scaling) -> str:
    """The CRD for the chosen tier. Tiers are explicit now: auto is vllm,
    --tier llm-d is LLMDEndpoint (also for a long-context fleet), and
    --tier llm-d-disagg is LLMDDisaggEndpoint."""
    return TIER_KIND[tier]


# HuggingFace architecture (config.json `architectures[0]`) -> vLLM
# `--tool-call-parser` id. The names are the ones vLLM registers and are
# version-specific: re-check them when the platform's vllmImage changes. Ordered
# most-specific first (llama4 before llama, gemma4 before gemma). Only high-confidence,
# tool-capable families are listed; anything else returns "" so the model
# deploys chat-only — the operator can still set toolCallParser by hand. This is
# the ONE place that knows the mapping, and the choice is written into the
# generated manifest: visible in the preview, versioned in git, overridable.
_ARCH_TOOL_PARSERS: list[tuple[str, str]] = [
    ("gemma4", "gemma4"),
    ("llama4", "llama4_pythonic"),
    ("qwen3", "hermes"),
    ("qwen2", "hermes"),
    ("mistral", "mistral"),
    ("mixtral", "mistral"),
    ("granite", "granite"),
    ("llama", "llama3_json"),
]


# Tokens a parser cannot start without (vLLM v0.33.0): Llama3JsonToolParser
# raises at startup when the tokenizer has no '<|python_tag|>', and many
# Llama-architecture models (SmolLM2, TinyLlama, ...) use another tokenizer.
# The other parsers above start without their tokens.
_PARSER_REQUIRED_TOKENS: dict[str, tuple[str, ...]] = {"llama3_json": ("<|python_tag|>",)}


def tool_call_parser_for(architecture: str, special_tokens: tuple[str, ...] | None = None) -> str:
    """Best-effort vLLM tool-call parser for a model architecture, or "" if none
    is known (deploy chat-only). Prefix match on the lowercased architecture,
    most specific first. With the tokenizer's special tokens known, a parser
    whose required tokens are missing is not chosen (vLLM would not start);
    unknown tokens (None) keep the parser."""
    a = (architecture or "").lower()
    for prefix, parser in _ARCH_TOOL_PARSERS:
        if a.startswith(prefix):
            needs = _PARSER_REQUIRED_TOKENS.get(parser, ())
            if special_tokens is not None and any(t not in special_tokens for t in needs):
                return ""
            return parser
    return ""


# vLLM parser ids are simple tokens (e.g. hermes, qwen3, deepseek_r1,
# llama4_pythonic). These values are interpolated into a manifest that --deploy
# commits and ArgoCD applies, so restrict them to a safe charset — same
# injection-safety posture as the model-id / name validation above.
_PARSER_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _valid_parser_name(value: str, flag: str) -> str:
    if not _PARSER_NAME_RE.match(value):
        sys.exit(f"error: invalid {flag} value {value!r} "
                 f"(expected a token like hermes, qwen3, or deepseek_r1).")
    return value


def _decode_only(o, users: int) -> float | None:
    """Per-user decode speed with no prompts being processed: what a benchmark
    measures after the first token (per_user_tok_s_at_users also counts the
    pauses other users' prompts cause)."""
    if getattr(o, "step", None) is None:
        return None
    from dataclasses import replace
    return round(per_user_tok_s(o.single_stream_tok_s, max(1, users), replace(o.step, prefill_s=0.0)), 1)


def worker_cpu_line(kind: str, gpus: int, dp: int, vcpu: int | None, args, *,
                    streams_large: bool = False, whole_node: bool = True) -> str | None:
    """The manifest's workerCpu line: --worker-cpu, else cpu.worker_cpu (None:
    the kind's default is enough, nothing is written)."""
    override = getattr(args, "worker_cpu", None)
    if override:
        return f'  workerCpu: "{_valid_cpu(override)}"   # set via --worker-cpu'
    cores = cpu.worker_cpu(kind, gpus, dp, vcpu, streams_large=streams_large, whole_node=whole_node)
    if not cores:
        return None
    why = ("the S3 cache streamer's reads while loading; the node is the model's alone"
           if cores > cpu.wanted_cpu(gpus, dp) else cpu.explain(gpus, dp))
    return f'  workerCpu: "{cores}"   # {why}'


_CPU_RE = re.compile(r"^(\d+(\.\d+)?|\d+m)$")


def _valid_cpu(value: str) -> str:
    v = str(value).strip()
    if not _CPU_RE.match(v) or v in ("0", "0m"):
        sys.exit(f"error: invalid --worker-cpu value {value!r} (expected cores like 48, 7.5 or 500m).")
    return v


# workerMemory / other Kubernetes quantities (e.g. 120Gi, 56Gi, 8G). Validated
# before interpolation into the manifest.
_QUANTITY_RE = re.compile(r"^\d+(\.\d+)?(Ei|Pi|Ti|Gi|Mi|Ki|E|P|T|G|M|K)?$")


def _valid_quantity(value: str, flag: str) -> str:
    v = value.strip()
    if not _QUANTITY_RE.match(v):
        sys.exit(f"error: invalid {flag} value {value!r} "
                 f"(expected a Kubernetes quantity like 120Gi, 56Gi, or 8G).")
    return v


def _yaml_scalar(v: str) -> str:
    """Quote an arbitrary extraArgs token safely for YAML.

    YAML is a strict superset of JSON, so a ``json.dumps`` string is always a
    valid YAML double-quoted scalar that decodes back to exactly ``v``. We
    delegate to the stdlib JSON encoder so every escape hazard (backslashes,
    both quote styles, \\t / \\0 / control chars, \\uXXXX, non-ASCII) is handled
    by a tested library rather than hand-rolled quoting.

    This matters because the token is user-supplied via ``--extra-arg`` and
    interpolated into a manifest that ``--deploy`` commits and ArgoCD applies:
    the previous hand-rolled logic left backslashes unescaped in its
    single-quote and no-quote branches, so a token ending in ``\\`` escaped the
    closing quote (unterminated scalar -> broken manifest) and a token like
    ``a\\tc`` was silently reinterpreted (``\\t`` -> TAB). ``json.dumps``
    (ensure_ascii=True) emits only escapes YAML also understands, so the round
    trip is exact. Newlines are still rejected up front as an input-sanity guard
    (a newline in a `vllm serve` arg is almost certainly a mistake)."""
    if "\n" in v or "\r" in v:
        sys.exit(f"error: --extra-arg value must not contain newlines: {v!r}")
    return json.dumps(v)


def _expand_extra_args(raw: list) -> list[str]:
    """Turn --extra-arg values into an ordered token list. A value that is a
    JSON array (starts with '[') is parsed and its elements are appended in
    order (the clean one-flag form). Any other value — including a JSON object
    like a --speculative-config payload — is kept as a single literal token."""
    out: list[str] = []
    for item in raw:
        s = item.strip() if isinstance(item, str) else item
        if isinstance(s, str) and s.startswith("["):
            try:
                parsed = json.loads(s)
            except ValueError:
                sys.exit(f"error: --extra-arg looks like a JSON array but did not parse: {item!r}")
            if not isinstance(parsed, list):
                sys.exit(f"error: --extra-arg JSON must be an array of tokens: {item!r}")
            for el in parsed:
                if isinstance(el, bool) or not isinstance(el, (str, int, float)):
                    sys.exit(f"error: --extra-arg array elements must be strings or numbers, got {el!r}")
                out.append(str(el))
        elif isinstance(s, str) and s.startswith("-") and " " in s:
            # "--max-num-seqs 64" in one string: the flag and its value (a JSON
            # payload after the flag stays one token).
            flag, value = s.split(" ", 1)
            out += [flag, value.strip()]
        else:
            out.append(item)
    return out


def _deployed_for(best, recipe, model, args, user_args: list[str]):
    """layout.deployed_layout for the manifest's option (a bare option without
    an instance: its own fields)."""
    from .layout import Deployed, deployed_layout, kv_field_is_set
    if getattr(best, "instance", None) is None:
        return Deployed(tp=best.tp_degree, dp=max(1, getattr(best, "dp_degree", 1)), pp=best.pp_degree)
    kv_set = kv_field_is_set(model, args.quant, args.kv_quant, user_args)
    return deployed_layout(best, recipe, getattr(args, "tp", None), user_args, args.kv_quant, kv_set)


def _disaggregated_for(model, recipe, gpu: str) -> Disaggregated | None:
    """The recipe's prefill/decode pools for `gpu`, when the site documents
    them."""
    from . import vllm_recipes
    return vllm_recipes.disaggregated_for(recipe, getattr(model, "model_id", ""), gpu)


def _disagg_role_layouts(disagg: Disaggregated | None, tp_pin: int | None,
                         instance_gpus: int | None = None) -> dict[str, Layout]:
    """The roles' layouts as the recipe states them. An explicit --tp wins
    over both (the caller then uses the recommender's own layout). A role
    wider than the node cannot be scheduled there."""
    if disagg is None:
        return {}
    if tp_pin is not None and (disagg.prefill.tp != tp_pin or disagg.decode.tp != tp_pin):
        return {}
    if instance_gpus is not None and (disagg.prefill.gpus > instance_gpus
                                      or disagg.decode.gpus > instance_gpus):
        return {}
    return {"prefill": disagg.prefill, "decode": disagg.decode}


def require_disaggregated(model, recipe, best, args) -> tuple[Disaggregated, dict[str, Layout]]:
    """The PD recipe and role layouts a disaggregated deployment needs.

    Disaggregation is not a generic fallback: its two pools need the recipe's
    own parallelism, flags and environment. Refuse to emit a manifest when
    the site has no pd_cluster rendering for the chosen GPU, or when that
    rendering cannot run on it."""
    from . import vllm_recipes
    inst = getattr(best, "instance", None)
    if inst is None:
        raise SystemExit("error: no GPU instance is selected for the disaggregated model")
    disagg = _disaggregated_for(model, recipe, inst.gpu)
    if disagg is None:
        note = vllm_recipes.lookup_disaggregated_note(model.model_id, inst.gpu)
        detail = f" ({note})" if note else ""
        raise SystemExit(
            f"error: {model.model_id} has no disaggregated recipe for {inst.gpu}{detail}; "
            f"use --tier vllm or --tier llm-d")
    roles = _disagg_role_layouts(disagg, getattr(args, "tp", None), inst.num_gpus)
    if not roles:
        raise SystemExit(
            f"error: the disaggregated recipe for {model.model_id} cannot be used on "
            f"{inst.name} with these flags; use --tier vllm or --tier llm-d")
    return disagg, roles


def _split_role_env(prefill: dict[str, str], decode: dict[str, str]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """(common, prefill-only, decode-only), preserving the roles' order. A key
    whose value differs between roles is not common: the role ConfigMaps are
    applied after the common one."""
    common_keys = {k for k in prefill.keys() & decode.keys() if prefill[k] == decode[k]}
    common = {k: v for k, v in prefill.items() if k in common_keys}
    p_only = {k: v for k, v in prefill.items() if k not in common_keys}
    d_only = {k: v for k, v in decode.items() if k not in common_keys}
    return common, p_only, d_only


def _env_field_lines(field: str, env: dict[str, str], comment: str) -> list[str]:
    if not env:
        return []
    return [f"  {field}:   # {comment}"] + [f"    {k}: {_yaml_scalar(v)}" for k, v in env.items()]


def restrict_to_disaggregated(model, recipe, opts: list[Option],
                              tp_pin: int | None = None) -> tuple[list[Option], str]:
    """For a disaggregated deployment, keep the GPU types for which the
    recipe actually has a pd_cluster rendering. Otherwise the recommender
    could pick a cheaper type that silently falls back to the aggregated
    recipe. If the recipe documents PD for no GPU type, leave every option
    and let the caller warn."""
    supported: list[Option] = []
    if recipe is None:
        return opts, ""
    for o in opts:
        disagg = _disaggregated_for(model, recipe, o.instance.gpu)
        if _disagg_role_layouts(disagg, tp_pin, o.instance.num_gpus):
            supported.append(o)
    if not supported or len(supported) == len(opts):
        return opts, ""
    names = sorted({gpu_name(o.instance.gpu) for o in supported})
    return supported, (f"the recipe's disaggregated rendering covers {', '.join(names)}; "
                       f"the other GPU types are left out.")


def build_endpoint_yaml(
    kind: str,
    model: ModelSpec, vram: VramEstimate, best: Option,
    args: argparse.Namespace,
    scaling: list[ScalingRecommendation] | None = None,
) -> tuple[str, str, str, str]:
    """Build the serving manifest (VLLMEndpoint | LLMDEndpoint |
    LLMDDisaggEndpoint) for the recommended config. All three front the same vLLM
    engine, so the sizing is identical — only the CRD kind, a few field names,
    and the target directory differ. Returns (name, yaml_path, yaml_body,
    commit_msg); used for both the printed snippet and --deploy so they can't
    drift."""
    name = model_name_from_id(model.model_id)
    # Validate the two externally-derived values before they are interpolated
    # into the manifest that --deploy commits and ArgoCD applies. model_id goes
    # into `model: "..."` and `name` into `name:`/the filename; a value with a
    # quote or newline would otherwise break or inject YAML (GitOps injection).
    if not is_valid_hf_model_id(model.model_id):
        sys.exit(f"error: refusing to emit a manifest for an unsafe model id: {model.model_id!r} "
                 f"(expected a Hugging Face id like org/name).")
    if not is_valid_model_name(name):
        sys.exit(f"error: model id {model.model_id!r} derives an invalid Kubernetes name {name!r} "
                 f"(must be an RFC 1123 label). Rename or pick a different model.")
    max_len = getattr(args, "max_model_len", None) or args.seq
    if scaling:
        best = scaling[0].option

    is_disagg = kind == "LLMDDisaggEndpoint"
    is_llmd = kind == "LLMDEndpoint"
    is_llmd_family = is_llmd or is_disagg
    # The llm-d kinds have no instanceType: they keep the instance's GPU type
    # (gpuNames), or a model that scales to zero can wake on any large GPU.
    pinned_gpu = (gpu_name(best.instance.gpu) if getattr(args, "instance_type", None) and is_llmd_family
                  and getattr(best, "instance", None) is not None else "")
    if pinned_gpu:
        sys.stderr.write(
            f"warning: --instance-type {args.instance_type} applies to the vllm tier only; {kind} has no "
            f"instanceType field, so the manifest keeps its GPU type (gpuNames: [{pinned_gpu}]) and "
            f"Karpenter picks the instance.\n")
    # shared time-slicing is a single-replica, non-llm-d feature.
    shared = (not scaling) and (not is_llmd_family) and best.total_gpus == 1 and best.shared_eligible

    directory  = KIND_DIR[kind]
    yaml_path  = f"{directory}/{name}.yaml"
    commit_msg = f"feat: deploy {name} ({kind})"

    if shared:
        min_vram_gib = max(1, math.ceil(best.per_gpu_need_gb * TIME_SLICE_REPLICAS * 1.10))
    else:
        min_vram_gib = max(1, math.ceil(best.per_gpu_need_gb * 1.15))
    # The floor must let the GPU chosen: its margin (15%) is wider than the fit
    # check's (10%), so a model near the limit got a floor above its own GPU
    # (gpt-oss-120b: 83 GiB on an 80 GB H100, never scheduled; 2026-12-06).
    chosen = getattr(best, "instance", None)
    if chosen is not None:
        min_vram_gib = min(min_vram_gib, int(chosen.vram_gb))
    worker_mem_gib = max(8, math.ceil(vram.weights_gb + 4))

    # Replica sizing — same math for every kind.
    min_replicas = scaling[0].replicas if scaling else 1

    lines: list[str] = [
        "apiVersion: kro.run/v1alpha1",
        f"kind: {kind}",
        "metadata:",
        f"  name: {name}",
        "  namespace: inference",
        "spec:",
        f'  model: "{model.model_id}"',
    ]
    recipe = recipe_for(getattr(model, "architecture", "") or "", getattr(model, "model_id", ""))
    image = getattr(args, "vllm_image", None) or (recipe.image if recipe else "")
    if image:
        origin = "set via --vllm-image" if getattr(args, "vllm_image", None) else "from the model's recipe"
        lines.append(f'  image: "{image}"   # {origin}')
    lines.append(f"  gpuCount: {best.total_gpus}")
    # Flags the user passes raw win over the fields that would emit them.
    extra = _expand_extra_args(list(getattr(args, "extra_arg", None) or []))
    user_flags = flag_names(extra)
    # The layout the table and the speed were computed on (layout.py): a
    # recipe's documented layout for this GPU type when it fills the node the
    # recommender picked (and needs no pipeline parallelism).
    inst = getattr(best, "instance", None)
    deployed = _deployed_for(best, recipe, model, args, extra)
    layout = deployed.recipe_layout
    # A disaggregated endpoint is not the aggregated recipe with two pools:
    # the site's pd_cluster rendering gives prefill and decode their own
    # parallelism, vLLM flags and environment. It must exist for the GPU type
    # being deployed, or the manifest is not emitted.
    if is_disagg:
        disagg, roles = require_disaggregated(model, recipe, best, args)
    else:
        disagg, roles = None, {}
    if deployed.tp > 1:
        lines.append(f"  tensorParallelSize: {deployed.tp}")
    if deployed.dp > 1:
        lines.append(f"  dataParallelSize: {deployed.dp}" + ("   # from the model's recipe" if layout else ""))
    if roles:
        # The common fields above remain the fallback for existing manifests;
        # the role fields are authoritative for this new disaggregated one.
        for role in ("prefill", "decode"):
            lay = roles[role]
            lines.append(f"  {role}GpuCount: {lay.gpus}   # from the recipe's pd_cluster rendering")
            lines.append(f"  {role}TensorParallelSize: {lay.tp}")
            lines.append(f"  {role}DataParallelSize: {lay.dp}")
            lines.append(f"  {role}ExpertParallel: {str(getattr(disagg, role + '_expert_parallel')).lower()}")
    # Expert parallelism spreads experts over GPUs: meaningless on one GPU.
    # With role layouts, each pool's flag above is authoritative.
    if (not roles and recipe and recipe.expert_parallel and best.total_gpus > 1
            and EXPERT_PARALLEL_FLAG not in user_flags):
        lines.append("  expertParallel: true   # from the model's recipe")
    if getattr(args, "stream_from_cache", False):
        lines.append("  streamFromCache: true   # weights streamed from the S3 model cache into GPU memory")
    # Pipeline parallelism: IE/vLLM only (the llm-d RGD is single-node TP).
    if deployed.pp > 1 and not is_llmd_family:
        lines.append(f"  pipelineParallelSize: {deployed.pp}")
    if shared:
        lines.append("  shared: true          # fits with headroom — up to 4 models share the GPU")

    lines.append(f"  maxModelLen: {max_len}" + (_AUTO_COMMENT if max_len == AUTO_MAX_MODEL_LEN else ""))
    lines.append(f"  minVramPerGpuGiB: {min_vram_gib}")
    # The recipe's flags depend on the GPU type: the manifest keeps Karpenter
    # on the type whose layout it carries (any instance of it, Spot or not).
    chosen_gpu = gpu_name(inst.gpu) if inst is not None else ""
    if chosen_gpu and chosen_gpu in getattr(args, "gpu_names", ()):
        lines.append(f"  gpuNames: [{chosen_gpu}]   # the GPU type of the recipe's layout; Karpenter picks the instance")
    elif pinned_gpu:
        lines.append(f"  gpuNames: [{pinned_gpu}]   # the GPU type of --instance-type; Karpenter picks the instance")
    wm_override = getattr(args, "worker_memory", None)
    if wm_override:
        lines.append(f'  workerMemory: "{_valid_quantity(wm_override, "--worker-memory")}"   # set via --worker-memory')
    else:
        lines.append(f'  workerMemory: "{worker_mem_gib}Gi"')
    streams_large = bool(getattr(args, "stream_from_cache", False)) and vram.weights_gb >= STREAM_ADVICE_MIN_GIB
    cpu_line = worker_cpu_line(kind, best.total_gpus, deployed.dp,
                               inst.vcpu if inst is not None else None, args, streams_large=streams_large,
                               whole_node=inst is not None and best.total_gpus == inst.num_gpus)
    if cpu_line:
        lines.append(cpu_line)

    if is_disagg:
        # Disaggregated scale tier: prefill (compute-bound) and decode (KV-cache/
        # bandwidth-bound) autoscale independently on their own signals. Size the
        # *max* per pool from the target load — decode holds the sessions so it
        # gets the majority (~1/3 prefill : 2/3 decode); min stays 1 (elastic;
        # scale to zero exists on LLMDEndpoint only).
        profile = pick_routing_profile(args)
        prefill_max, decode_max = disagg_maxima(args, scaling)
        lines.append("  prefillMinReplicas: 1")
        lines.append(f"  prefillMaxReplicas: {prefill_max}")
        lines.append("  prefillTargetQueueDepth: 20   # scale prefill on vLLM queue depth (compute-bound)")
        lines.append("  decodeMinReplicas: 1")
        lines.append(f"  decodeMaxReplicas: {decode_max}")
        lines.append("  decodeTargetKvCachePct: 85     # scale decode on KV-cache utilization (memory-bound)")
        lines.append("  pdDisaggregation: prefix-based # disaggregate only when the non-cached prompt suffix is long enough")
        lines.append(f"  routingProfile: {profile}   # EPP KV/prefix/load-aware weights for this workload")
        # Opt-in heterogeneous nodepools: worth it only for a large model with a
        # sustained multi-replica decode fleet (match prefill→compute /
        # decode→bandwidth hardware). Below the threshold, stay on the shared
        # gpu-inference pool (schema default) to avoid the cross-node KV hop.
        if model.params >= PD_SPLIT_MIN_PARAMS and decode_max >= 2:
            lines.append("  prefillNodePool: gpu-prefill   # compute-optimized (prefill is FLOP-bound)")
            lines.append("  decodeNodePool: gpu-decode     # bandwidth-optimized (decode is HBM-bound)")
    elif is_llmd:
        # Scale tier: KEDA autoscales the pool on the requests in flight that the
        # EPP reports, and the EPP routes across the live replicas. The
        # recommender sizes the *peak* (maxReplicas) for the target load;
        # minReplicas stays at 1 for cost (scale up on demand — raise it for a
        # warm baseline, or --min-replicas 0 to scale to zero when idle).
        # targetInflight is the per-replica scale target (the RGD default).
        profile = pick_routing_profile(args)
        floor, peak = llmd_replica_range(args, scaling)
        if floor == 0:
            lines.append("  minReplicas: 0   # scale to zero when idle; the first request after that waits for a cold start")
            streamed = bool(getattr(args, "stream_from_cache", False))
            idle = scale_to_zero_after(vram.weights_gb, streamed)
            lines.append(f"  scaleToZeroAfterSeconds: {idle}   # idle time before the last replica stops"
                         + ("" if idle == SCALE_TO_ZERO_MIN_S else "; at least a cold start, so the first load finishes"))
            lines.append(f"  coldStartTimeoutSeconds: {cold_start_timeout(vram.weights_gb, streamed)}   "
                         f"# how long a request waits for the model to start (expected cold start "
                         f"~{cold_start_seconds(vram.weights_gb, streamed) // 60} min)")
        else:
            lines.append(f"  minReplicas: {floor}")
        lines.append(f"  maxReplicas: {peak}")
        # As VLLMEndpoint (below): a whole node or large weights, one replica
        # or none normally running, an update stops the old pod first.
        whole_node = inst is not None and inst.num_gpus >= 8 and best.total_gpus == inst.num_gpus
        if is_llmd and floor <= 1 and (whole_node or vram.weights_gb >= STREAM_ADVICE_MIN_GIB):
            lines.append("  surgeOnUpdate: false   # holds a whole GPU node: an update stops the old pod first")
        lines.append("  targetInflight: 16   # requests in flight per replica before KEDA adds one")
        lines.append(f"  routingProfile: {profile}   # EPP KV/prefix/load-aware weights for this workload")
    elif kind == "VLLMEndpoint":
        # vLLM is the fixed-size tier — no built-in autoscaler, so a single
        # replica count (not min/max). The llm-d tier is the scale path.
        # Optional exact instance-type pin (--instance-type): cli.py has already
        # verified the model fits this type and sized gpuCount/TP to it, so we
        # just emit the field. Placement is deterministic — the pod stays Pending
        # if the type is unavailable instead of upsizing to a bigger box.
        if getattr(args, "instance_type", None):
            lines.append(f"  instanceType: {args.instance_type}   # pinned via --instance-type")
        lines.append(f"  replicas: {min_replicas}")
        # One replica holding a whole large GPU node, or large weights: on an
        # update, stop the old pod before starting the new one, so a second node
        # is never launched (and billed) for the length of a load.
        whole_node = inst is not None and inst.num_gpus >= 8 and best.total_gpus == inst.num_gpus
        if min_replicas == 1 and (whole_node or vram.weights_gb >= STREAM_ADVICE_MIN_GIB):
            lines.append("  surgeOnUpdate: false   # holds a whole GPU node: an update stops the old pod first")
        # The hf-cache emptyDir stages the full checkpoint (HF download or S3
        # cache sync) — the RGD default is 100Gi, so oversize it explicitly for
        # big models (weights + 15% for tokenizer/config/partial-download slack).
        hf_cache_gib = math.ceil(vram.weights_gb * 1.15)
        if hf_cache_gib > 100 and not getattr(args, "stream_from_cache", False):
            if inst is not None and dedicated_nodepool(inst) == "gpu-large":
                where = "staged on the node's local NVMe (gpu-large pool)"
            else:
                where = "also ensure the node volume fits (tfvar gpu_node_volume_size_gib)"
            lines.append(f'  hfCacheSize: "{hf_cache_gib}Gi"  # model weights are '
                         f'~{vram.weights_gb:,.0f} GiB — {where}')

    # Tool/function calling applies to all three tiers (each fronts vLLM). An
    # explicit --tool-call-parser wins; otherwise auto-enable it for known
    # tool-capable families so tool_choice:auto works out of the box. Written
    # explicitly so it's visible and overridable (delete for chat-only, or change
    # if you pin a different vllmImage). Unknown families emit nothing (chat-only).
    # Pass --tool-call-parser none to force chat-only on an auto-detected family.
    override = getattr(args, "tool_call_parser", None)
    if override is not None:
        override = override.strip()
        if override.lower() in ("", "none"):
            parser = ""  # explicit opt-out -> chat-only
        else:
            parser = _valid_parser_name(override, "--tool-call-parser")
        origin = "set via --tool-call-parser"
    elif recipe and recipe.tool_call_parser:
        parser = recipe.tool_call_parser
        origin = "from the model's recipe"
    else:
        parser = tool_call_parser_for(model.architecture, getattr(model, "special_tokens", None))
        origin = f"auto-detected from {model.architecture}"
    if parser:
        lines.append(f"  toolCallParser: {parser}   # {origin} — enables tool calling; remove for chat-only")
    if recipe and recipe.reasoning_parser and REASONING_PARSER_FLAG not in user_flags:
        lines.append(f"  reasoningParser: {recipe.reasoning_parser}   # from the model's recipe")

    # extraArgs: raw --extra-arg tokens appended verbatim to `vllm serve`.
    # JSON-array values are expanded in order; other values stay literal.
    # The fields that make vLLM serve what was sized, unless the user passes
    # the same flag raw.
    emitted: set[str] = set()
    for fname, value in serving_fields(model, args.quant, args.kv_quant).items():
        if FIELD_FLAGS[fname] not in user_flags:
            lines.append(f"  {fname}: {value}")
            emitted.add(FIELD_FLAGS[fname])
    gpu = inst.gpu if inst is not None else ""
    # Aggregated tiers: the common recipe's flags. Disaggregated tiers: each
    # role's own rendered flags, so decode-only flags (e.g. FULL_DECODE_ONLY)
    # are not silently applied to prefill, and vice versa.
    extra = [*extra, *([] if roles else recipe_extra_args(recipe, user_flags | emitted, layout, gpu))]
    if (not roles and getattr(args, "speculative_on", False)
            and speculative.SPECULATIVE_FLAG not in user_flags):
        extra += list(recipe.speculative)
    if extra:
        lines.append("  extraArgs:   # raw vLLM flags appended to `vllm serve`")
        for a in extra:
            lines.append(f"    - {_yaml_scalar(a)}")
    if roles:
        for role in ("prefill", "decode"):
            role_extra = layout_extra_args(roles[role], user_flags | emitted)
            if (getattr(args, "speculative_on", False) and recipe
                    and speculative.SPECULATIVE_FLAG not in user_flags
                    and speculative.SPECULATIVE_FLAG not in flag_names(role_extra)):
                role_extra += list(recipe.speculative)
            if role_extra:
                lines.append(f"  {role}ExtraArgs:   # the recipe's {role} pool flags")
                for a in role_extra:
                    lines.append(f"    - {_yaml_scalar(a)}")
        streamed = bool(getattr(args, "stream_from_cache", False))
        prefill_env = with_platform_env(vram.weights_gb, roles["prefill"].env, streamed=streamed)
        decode_env = with_platform_env(vram.weights_gb, roles["decode"].env, streamed=streamed)
        common_env, prefill_only, decode_only = _split_role_env(prefill_env, decode_env)
        lines += extra_env_lines(vram.weights_gb, tuple(common_env.items()), streamed=streamed)
        lines += _env_field_lines("prefillExtraEnv", prefill_only, "the recipe's prefill pool environment")
        lines += _env_field_lines("decodeExtraEnv", decode_only, "the recipe's decode pool environment")
    else:
        lines += extra_env_lines(vram.weights_gb, recipe_env(recipe, layout, gpu),
                                 streamed=bool(getattr(args, "stream_from_cache", False)))

    yaml_body = "\n".join(lines) + "\n"
    return name, yaml_path, yaml_body, commit_msg


def _tier_reason(kind: str, args: argparse.Namespace) -> str:
    """Why this serving tier, for the "Serving tier:" line."""
    if kind == "LLMDEndpoint" and getattr(args, "min_replicas", None) == 0:
        # May well be a single replica: the tier is chosen for scale to zero.
        return "llm-d, to scale to zero (--min-replicas 0)"
    if kind == "VLLMEndpoint" and getattr(args, "target_users", None) is not None:
        return "fixed replicas on plain vLLM; --tier llm-d autoscales"
    return {"LLMDDisaggEndpoint": "llm-d, prefill and decode in separate pools (the recipe's)",
            "LLMDEndpoint": "llm-d: autoscaling, KV-, prefix- and load-aware routing",
            "VLLMEndpoint": "one replica on plain vLLM, no router"}.get(kind, kind)


def _print_recipe(model: ModelSpec, best: Option, scaling: list[ScalingRecommendation] | None,
                  C: type, args: argparse.Namespace | None = None) -> None:
    """Which recipe was applied, where it comes from, and what it leaves out."""
    from . import summary_parts as sp
    recipe = recipe_for(model.architecture, model.model_id)
    if recipe is None:
        from .vllm_recipes import lookup_note
        note = lookup_note(model.model_id)
        if note:
            print(f"{C.YELLOW}  recipe: {note}.{C.RESET}")
        return
    chosen = scaling[0].option if scaling else best
    dated = f" (updated {recipe.checked})" if recipe.checked else ""
    print(f"{C.DIM}  recipe: {recipe.architecture} — {recipe.source}{dated}.{C.RESET}")
    kind = resolve_kind(pick_tier(args, best, scaling), args, scaling) if args is not None else ""
    disagg = (_disaggregated_for(model, recipe, chosen.instance.gpu)
              if kind == "LLMDDisaggEndpoint" and chosen.instance is not None else None)
    roles = (_disagg_role_layouts(disagg, getattr(args, "tp", None), chosen.instance.num_gpus)
             if disagg else {})
    if roles:
        print(f"{C.DIM}    disaggregated: prefill {roles['prefill'].label}, "
              f"decode {roles['decode'].label} — {disagg.source}.{C.RESET}")
    else:
        applied = [f"image {recipe.image}" if recipe.image else "",
                   "expert parallelism" if recipe.expert_parallel else "",
                   f"parsers {'/'.join(p for p in (recipe.tool_call_parser, recipe.reasoning_parser) if p)}"
                   if recipe.tool_call_parser or recipe.reasoning_parser else "",
                   " ".join(recipe.extra_args)]
        print(f"{C.DIM}    applied: {', '.join(a for a in applied if a)}.{C.RESET}")
    if getattr(args, "speculative_note", ""):
        for line in textwrap.wrap(args.speculative_note, width=94):
            print(f"{C.DIM}    {line}{C.RESET}")
    deployed = _deployed_for(chosen, recipe, model, args, _expand_extra_args(list(getattr(args, "extra_arg", None) or [])))
    layout = deployed.recipe_layout
    if roles:
        pass
    elif layout is not None:
        print(f"{C.DIM}    layout for {chosen.instance.gpu}: {deployed.label}.{C.RESET}")
    elif not recipe.layouts:
        print(f"{C.DIM}    the recipe documents no layout for EC2 GPUs: the recommender's own layout is used.{C.RESET}")
    elif sp.follows_documented_engine(recipe, deployed):
        print(f"{C.DIM}    layout for {chosen.instance.gpu}: {deployed.label}, as the recipe documents it for "
              f"{sp.documented_gpus(recipe)} (not for {chosen.instance.gpu}).{C.RESET}")
    else:
        print(f"{C.YELLOW}    no documented layout for {chosen.instance.gpu} "
              f"({chosen.total_gpus} GPUs): the recommender's own layout is used. "
              f"Documented for: {', '.join(recipe.layouts) or 'none'}.{C.RESET}")
    if gpu_name(chosen.instance.gpu) in getattr(args, "gpu_names", ()):
        print(f"{C.DIM}    GPU type: {gpu_name(chosen.instance.gpu)}, the layout's (gpuNames); Karpenter picks "
              f"the instance.{C.RESET}")
    if getattr(args, "gpu_note", ""):
        print(f"{C.YELLOW}    {args.gpu_note}{C.RESET}")
    gpu_args = recipe.gpu_args.get(chosen.instance.gpu, ())
    if gpu_args:
        print(f"{C.DIM}    flags for {chosen.instance.gpu}: {' '.join(gpu_args)}.{C.RESET}")
    for note in recipe.notes:
        print(f"{C.DIM}    note: {note}{C.RESET}")


_AUTO_COMMENT = "   # the model's full window when the KV cache holds it, else the most it holds (vLLM fits it)"


def _print_serving(model: ModelSpec, vram: VramEstimate, best: Option,
                   args: argparse.Namespace, C: type,
                   scaling: list[ScalingRecommendation] | None = None) -> None:
    """The Serving section's lines: what the tier, the recipe and the manifest
    set, and what to know about them. (The tier is the section's title.)"""
    tier = pick_tier(args, best, scaling)
    kind = resolve_kind(tier, args, scaling)
    problem = deploy_problem(model, args.quant, args.kv_quant)
    if problem:
        print(f"  {C.YELLOW}⚠ {problem}{C.RESET}")
    if kind in ("LLMDEndpoint", "LLMDDisaggEndpoint") and getattr(args, "min_replicas", None) == 0:
        streamed = bool(getattr(args, "stream_from_cache", False))
        secs = cold_start_seconds(vram.weights_gb, streamed)
        if secs > COLD_START_MAX_S:
            note = (f"scale to zero: from zero this model takes about {math.ceil(secs / 60)} minutes to start "
                    f"(a GPU node, the image, {vram.weights_gb:,.0f} GiB of weights, the engine), and the router "
                    f"holds a request at most {COLD_START_MAX_S} s ({COLD_START_MAX_S // 60} minutes). The request "
                    f"that wakes it fails; later ones are answered once it is up. To answer every request, keep it "
                    f"warm with --min-replicas 1.")
            for i, line in enumerate(textwrap.wrap(note, width=94)):
                print(f"  {C.YELLOW}{'⚠ ' if i == 0 else '  '}{line}{C.RESET}")
        else:
            print(f"  {C.DIM}scale to zero: expected cold start ~{math.ceil(secs / 60)} min; the first request after "
                  f"an idle period waits that long.{C.RESET}")
    _print_recipe(model, best, scaling, C, args)
    chosen = scaling[0].option if scaling else best
    if dedicated_nodepool(chosen.instance) == "gpu-large":
        print(f"{C.DIM}  node pool: gpu-large ({chosen.instance.name}) — local NVMe as scratch for the weights; "
              f"capacity is scarce; a Capacity Block reserves it (./platformctl capacity {chosen.instance.name}).{C.RESET}")
    if getattr(args, "stream_from_cache", False):
        print(f"{C.DIM}  weights: streamed from the S3 model cache (streamFromCache), not downloaded.{C.RESET}")
    elif getattr(args, "cache_note", ""):
        print(f"{C.YELLOW}  weights: {args.cache_note}{C.RESET}")
    override = getattr(args, "tool_call_parser", None)
    if override is not None:
        ov = override.strip()
        if ov.lower() in ("", "none"):
            print(f"{C.DIM}  tool calling: disabled — chat-only (via --tool-call-parser none).{C.RESET}")
        else:
            print(f"{C.DIM}  tool calling: enabled — --tool-call-parser {ov} (via --tool-call-parser).{C.RESET}")
    elif recipe_for(model.architecture, model.model_id) is None:
        parser = tool_call_parser_for(model.architecture, getattr(model, "special_tokens", None))
        if parser:
            print(f"{C.DIM}  tool calling: enabled — --tool-call-parser {parser} "
                  f"(auto-detected from {model.architecture}; remove toolCallParser for chat-only).{C.RESET}")
    extra = _expand_extra_args(list(getattr(args, "extra_arg", None) or []))
    if extra:
        print(f"{C.DIM}  extraArgs: {' '.join(extra)} (appended to `vllm serve`).{C.RESET}")
    if kind in ("LLMDEndpoint", "LLMDDisaggEndpoint"):
        prof = pick_routing_profile(args)
        print(f"{C.DIM}  routingProfile '{prof}' baked into the manifest (EPP scorer weights).{C.RESET}")
        if kind == "LLMDDisaggEndpoint":
            print(f"{C.BOLD}  ⚑ disaggregated: separate prefill (KV producer) + decode (KV consumer) pools "
                  f"for long context (~{disagg_context(args)} tok).{C.RESET}")
            print(f"{C.DIM}    Runtime P/D needs a NIXL-enabled vLLM image.{C.RESET}")
        elif scaling:
            base = scaling[0].replicas
            eff = llmd_replicas(base, prof)
            if eff < base:
                pct = int((1 - ROUTING_EFFICIENCY.get(prof, 0.85)) * 100)
                print(f"{C.DIM}  routing efficiency (~{pct}% for '{prof}'): "
                      f"{eff} replicas vs {base} for round-robin vLLM.{C.RESET}")


def _layout_fields(o: Option) -> dict:
    """The deployed layout (layout.py) of an option, for --json."""
    lay = o.layout
    return {"dp_degree": lay.dp, "layout": lay.label, "max_num_seqs": lay.max_seqs,
            "max_concurrent_seqs": lay.max_concurrent}


def print_json(
    model:     ModelSpec,
    vram:      VramEstimate,
    opts:      list[Option],
    best:      Option | None,
    args:      argparse.Namespace,
    price_src: str,
    scaling:   list[ScalingRecommendation] | None = None,
) -> None:
    payload = {
        "model": {
            "id":           model.model_id,
            "params":       model.params,
            "architecture": model.architecture,
            "num_layers":   model.num_layers,
            "hidden_size":  model.hidden_size,
            "num_heads":    model.num_heads,
            "num_kv_heads": model.num_kv_heads,
            "is_moe":       model.is_moe,
            "num_experts":  model.num_experts,
            "checkpoint_quant":        model.checkpoint_quant,
            "checkpoint_quant_method": model.checkpoint_quant_method,
            "checkpoint_bytes":        model.checkpoint_bytes,
            "warnings":     model.warnings,
        },
        "request": {
            "weight_quant": args.quant,
            "kv_quant":     args.kv_quant,
            "seq_len":      args.seq,
            "batch_size":   args.batch,
            # Set when the sizing is a what-if this checkpoint cannot be served as.
            "deploy_problem": deploy_problem(model, args.quant, args.kv_quant),
            "users":        args.users,
            "tp_pin":       args.tp,
            "region":       args.region,
            "max_price":    None if math.isinf(args.max_price) else args.max_price,   # None: no ceiling
            "price_source": price_src,
        },
        "vram_gb": {
            "weights":     round(vram.weights_gb, 3),
            "kv_cache":    round(vram.kv_cache_gb, 3),
            "activations": round(vram.activations_gb, 3),
            "overhead":    round(vram.overhead_gb, 3),
            "total":       round(vram.total_gb, 3),
        },
        "options": [
            {
                "instance":             o.instance.name,
                "gpu":                  o.instance.gpu,
                "num_gpus":             o.instance.num_gpus,
                "vram_gb_per_gpu":      o.instance.vram_gb,
                "hbm_bandwidth_tb_s":   o.instance.hbm_bandwidth_tb_s,
                "compute_capability":   o.instance.compute_capability,
                "arch_family":          o.instance.arch_family,
                "tp_degree":            o.tp_degree,
                "pp_degree":            o.pp_degree,
                **_layout_fields(o),
                "per_gpu_need_gb":      round(o.per_gpu_need_gb, 3),
                "headroom_gb":          round(o.headroom_gb, 3),
                "single_stream_tok_s":  round(o.single_stream_tok_s, 1),
                "per_user_tok_s_at_users": round(o.per_user_tok_s_at_users, 1),
                "decode_tok_s_per_user": _decode_only(o, args.users),
                "speculative":          o.speculative,
                "price_usd_h":          round(o.price_usd_h, 4),
                "monthly_usd":          round(o.price_usd_h * 730, 2),
                "nodepool":             o.nodepool,
                "shared_eligible":      o.shared_eligible,
                "over_price_ceiling":   o.over_price_ceiling,
                "quant_warning":        o.quant_warning,
                "notes":                o.notes,
            }
            for o in opts[: args.limit]
        ],
        "recommended": None if not best else {
            "instance":             best.instance.name,
            "tp_degree":            best.tp_degree,
            "pp_degree":            best.pp_degree,
            **_layout_fields(best),
            "total_gpus":           best.total_gpus,
            "nodepool":             best.nodepool,
            "shared_eligible":      best.shared_eligible,
            "single_stream_tok_s":  round(best.single_stream_tok_s, 1),
            "per_user_tok_s_at_users": round(best.per_user_tok_s_at_users, 1),
            "decode_tok_s_per_user": _decode_only(best, args.users),
            "speed_uncertainty": SPEED_UNCERTAINTY,   # the estimate can be off by this share (leave-one-out)
            "price_usd_h":          round(best.price_usd_h, 4),
            "monthly_usd":          round(best.price_usd_h * 730, 2),
            "over_price_ceiling":   best.over_price_ceiling,
            "quant_warning":        best.quant_warning,
        },
    }
    if best:
        # The CRD the manifest would use, and the replica floor on the llm-d
        # scale tier (the only one with minReplicas; null elsewhere).
        kind = resolve_kind(pick_tier(args, best, scaling), args, scaling)
        floor = 1 if args.min_replicas is None else args.min_replicas
        payload["serving"] = {
            "tier":         next(t for t, k in TIER_KIND.items() if k == kind),
            "kind":         kind,
            "min_replicas": floor if kind == "LLMDEndpoint" else None,
        }
    if scaling:
        best_s = scaling[0]
        payload["scaling"] = {
            "target_users":       args.target_users,
            "target_tok_s":       args.target_tok_s,
            "utilization_factor": args.utilization,
            "recommended": {
                "instance":                    best_s.option.instance.name,
                "tp_degree":                   best_s.option.tp_degree,
                **_layout_fields(best_s.option),
                "replicas":                    best_s.replicas,
                "max_concurrency_per_instance": best_s.max_concurrency_per_inst,
                "effective_capacity_per_inst":  best_s.effective_capacity,
                "fleet_capacity":              best_s.effective_capacity * best_s.replicas,
                "estimated_tok_s_per_user":    round(best_s.estimated_tok_s_per_user, 1),
                "slo_capped":                  best_s.slo_capped,
                "slo_unmet":                   best_s.slo_unmet,
                "fleet_cost_usd_h":            round(best_s.fleet_cost_usd_h, 4),
                "fleet_monthly_usd":           round(best_s.fleet_monthly_usd, 2),
                "total_gpus":                  best_s.replicas * best_s.option.total_gpus,
                "nodepool":                    best_s.option.nodepool,
            },
            "alternatives": [
                {
                    "instance":                    s.option.instance.name,
                    "tp_degree":                   s.option.tp_degree,
                    **_layout_fields(s.option),
                    "replicas":                    s.replicas,
                    "max_concurrency_per_instance": s.max_concurrency_per_inst,
                    "effective_capacity_per_inst":  s.effective_capacity,
                    "estimated_tok_s_per_user":    round(s.estimated_tok_s_per_user, 1),
                    "slo_capped":                  s.slo_capped,
                    "slo_unmet":                   s.slo_unmet,
                    "fleet_cost_usd_h":            round(s.fleet_cost_usd_h, 4),
                    "fleet_monthly_usd":           round(s.fleet_monthly_usd, 2),
                    "nodepool":                    s.option.nodepool,
                }
                for s in scaling[: args.limit]
            ],
        }
    payload["choice"] = choice_json(args)
    from .quotas import as_json
    payload["launch_check"] = as_json(getattr(args, "quota", None))
    print(json.dumps(payload, indent=2))


def choice_json(args: argparse.Namespace) -> dict | None:
    """The pick and the options table's rows (choice.py), as --json shows them."""
    import math as _math
    from . import choice
    chosen = getattr(args, "choice", None)
    if not chosen or chosen[1] is None:
        return None
    cands, pick, pins = chosen
    rows = choice.alternatives(cands, pick, pins=pins,
                               over_price=not _math.isinf(getattr(args, "max_price", _math.inf)))
    return {"recipe_pins_hardware": pins, "options": choice.as_json(rows, pick, pins)}
