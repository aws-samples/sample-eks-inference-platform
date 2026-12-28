"""new-model's default output for a model on one node or a fleet of them.

Short, and from the same numbers as --verbose (render.print_human): the pick,
its speed, context, serving and weights, the other types the model fits on,
what the operator must act on, and the manifest. Shape: summary_parts.py.
"""

from __future__ import annotations

import argparse
import math
import shlex

from . import summary_parts as sp
from .cache import STREAM_ADVICE_MIN_GIB, cache_bucket
from .catalog import CATALOG_PRICING_REGION, dedicated_nodepool, nodepool_refusal
from .context import AUTO_MAX_MODEL_LEN
from .decision import context_tokens
from .precision import deploy_problem
from .recipes import recipe_for
from .recommend import Option
from .render import (COLD_START_MAX_S, _deploy_command, _disagg_role_layouts, _disaggregated_for,
                     _expand_extra_args, _no_price_flag, build_endpoint_yaml, cold_start_seconds,
                     disagg_maxima, int4_alternative, llmd_replica_range, pick_tier, resolve_kind)
from .scaling import MIN_USABLE_TOK_S, ScalingRecommendation
from .throughput import per_user_tok_s
from .ux import _palette, _should_use_colour


def _speed(o: Option, users: int) -> float:
    return per_user_tok_s(o.single_stream_tok_s, max(1, users), o.step)


def _floor(args: argparse.Namespace) -> float:
    return getattr(args, "speed_floor", 0.0) or MIN_USABLE_TOK_S


def replicas_of(kind: str, args, scaling) -> tuple[int, int]:
    """(fewest, most) replicas the manifest runs."""
    if kind == "LLMDEndpoint":
        return llmd_replica_range(args, scaling)
    if kind == "LLMDDisaggEndpoint":
        prefill, decode = disagg_maxima(args, scaling)
        return 2, prefill + decode
    n = scaling[0].replicas if scaling else 1
    return n, n


def _switched_command(args, model_id: str, extra: tuple[str, ...]) -> str:
    """The previewed command with the tier, scaling and placement flags
    replaced by `extra`; the HF token stays a placeholder."""
    given = shlex.split(_deploy_command(args, model_id))
    drop_value = {"--tier", "--min-replicas", "--instance-type", "--nodes"}
    out: list[str] = []
    skip = False
    for word in given:
        if skip:
            skip = False
            continue
        if word in drop_value:
            skip = True
            continue
        if any(word.startswith(flag + "=") for flag in drop_value):
            continue
        out.append(word)
    return shlex.join([*out, *extra])


def _tier_command(args, model_id: str, tier: str, extra: tuple[str, ...] = ()) -> str:
    """The previewed command, switched to another tier."""
    return _switched_command(args, model_id, ("--tier", tier, *extra))


def tier_tips(model, o: Option, args, kind: str) -> list[str]:
    """What the simple VLLMEndpoint default does not do, and the command for
    it: llm-d for scale-to-zero, and the recipe's disaggregated tier when the
    site has a usable pd_cluster rendering for this GPU. (A group of nodes is
    a row of the options table.)"""
    if kind != "VLLMEndpoint":
        return []
    tips: list[str] = []
    # The llm-d tiers run one node per replica with tensor parallelism only:
    # a layout that needs pipeline stages cannot move there.
    if (getattr(o, "pp_degree", 1) or 1) <= 1:
        scale = _tier_command(args, model.model_id, "llm-d", ("--min-replicas", "0"))
        tips.append(f"scale to zero with llm-d: ./platformctl new-model {scale}")
    recipe = recipe_for(model.architecture or "", model.model_id)
    disagg = _disaggregated_for(model, recipe, o.instance.gpu)
    if _disagg_role_layouts(disagg, getattr(args, "tp", None), o.instance.num_gpus):
        pd = _tier_command(args, model.model_id, "llm-d-disagg")
        tips.append(f"disaggregated (recipe available): ./platformctl new-model {pd}")
    return tips


def sizing_tip(args) -> str:
    """How to size for a real load, when the command did not say one."""
    if getattr(args, "sizing_given", (True, True)) == (False, False):
        return "sized for one user; for N concurrent users at T tok/s each: --users N --target-tok-s T"
    if getattr(args, "sizing_given", (True, True)) == (True, False):
        return "for a speed each user must get, too: --target-tok-s T"
    return ""


def load_words(args, fleet) -> str:
    """"for one user", "for 64 users at 50 tok/s each": the load the pick is sized for."""
    users = args.target_users if fleet else max(1, args.users)
    target = getattr(args, "sizing_given", (True, True))[1] and args.target_tok_s > 0
    who = "one user" if users == 1 else f"{users:,} users"
    return f"for {who}" + (f" at {args.target_tok_s:,.0f} tok/s each" if target else "")


# --------------------------------------------------------------------------- #
# The rows under the pick                                                     #
# --------------------------------------------------------------------------- #

def pick_line(o: Option, kind: str, args, scaling, price_src: str, C: type) -> str:
    """"→ p5e.48xlarge · 8× H200 141 GB · TP4 × DP2 · $63.30/hr (...)"; for
    several replicas the price goes to its own row (cost_text)."""
    low, high = replicas_of(kind, args, scaling)
    inst = o.instance
    count = "" if high == 1 else (f"{high}× " if low == high else f"{low}–{high}× ")
    layout = f" · {o.layout.label}" if o.total_gpus > 1 else ""
    head = f"{C.GREEN}✓{C.RESET} {C.BOLD}{count}{inst.name}{C.RESET} · {sp.gpus_text(inst, o.total_gpus)}"
    if high > 1:
        return f"{head} each{layout}"
    origin = sp.price_origin(price_src, args.region)
    return f"{head}{layout} · {sp.money(o.price_usd_h)} ({sp.monthly(o.price_usd_h)}, {origin})"


def cost_text(o: Option, kind: str, args, scaling, price_src: str) -> str:
    """The price of several replicas: each, and at the most the manifest runs."""
    low, high = replicas_of(kind, args, scaling)
    origin = sp.price_origin(price_src, args.region)
    if low == high:
        return (f"{sp.money(o.price_usd_h * high)} for {high} replicas ({sp.money(o.price_usd_h)} each; "
                f"{sp.monthly(o.price_usd_h * high)}, {origin})")
    return (f"{sp.money(o.price_usd_h)} per replica, up to {sp.money(o.price_usd_h * high)} at {high} "
            f"({sp.monthly(o.price_usd_h * high)}, {origin})")


def serving_replicas(kind: str, args, scaling) -> tuple[int, str]:
    """The replicas that serve the answers at the most the manifest runs, and
    their name: with P/D, the decode pool."""
    if kind == "LLMDDisaggEndpoint":
        return disagg_maxima(args, scaling)[1], "decode replicas"
    return replicas_of(kind, args, scaling)[1], "replicas"


def fleet_speed(o: Option, args, kind: str, scaling) -> float:
    """Per-user speed with the users spread over the most replicas the manifest
    runs. With P/D the decode replicas process no prompts (the prefill pool does)."""
    n, _ = serving_replicas(kind, args, scaling)
    load = math.ceil(args.target_users / n)
    if kind == "LLMDDisaggEndpoint" and o.step is not None:
        from dataclasses import replace
        return per_user_tok_s(o.single_stream_tok_s, load, replace(o.step, prefill_s=0.0))
    return _speed(o, load)


def speed_text(o: Option, args, kind: str, scaling) -> str:
    """The speed for one user, and at the load asked for (--users). No most
    users a replica serves: that depends on the prompts and contexts a
    deployment sees, so it is measured, not promised."""
    if scaling and args.target_users:
        n, what = serving_replicas(kind, args, scaling)
        spread = f" over {n} {what}" if n > 1 else ""
        fleet = f"~{fleet_speed(o, args, kind, scaling):.0f} tok/s each at {args.target_users:,} concurrent users{spread}"
        return users_words(_speed(o, 1), _floor(args), [fleet])
    asked = [f"~{_speed(o, args.users):.0f} tok/s each at {args.users:,} concurrent users"] if args.users > 1 else []
    return users_words(_speed(o, 1), _floor(args), asked)


def users_words(one_user: float, floor: float, extra: list[str]) -> str:
    """"~89 tok/s for one user · ~31 tok/s each at 64 concurrent users
    (estimated, ±35%)": one user, then `extra` (the load asked for); for one
    user alone, whether it is under a usable speed."""
    parts = [f"~{one_user:.0f} tok/s for one user", *extra]
    if not extra and one_user < floor:
        parts.append(f"below a usable {floor:.0f} tok/s")
    return " · ".join(parts) + f" ({sp.band()})"


def context_text(model, vram, o: Option, args) -> str:
    if getattr(args, "max_model_len", None) != AUTO_MAX_MODEL_LEN:
        return f"{args.seq:,} tokens per request (--seq)"
    held = context_tokens(model, vram, o, args)
    if held >= model.max_position:
        return f"the model's full window, {model.max_position:,} tokens per request"
    return f"up to ~{round(held, -2):,} tokens per request"


def serving_text(kind: str, model, o: Option, args, scaling, shared: bool) -> str:
    low, high = replicas_of(kind, args, scaling)
    if kind == "LLMDEndpoint":
        tier = (f"llm-d, scales to zero, up to {high} replica{'s' if high > 1 else ''}" if low == 0
                else f"llm-d, {low}–{high} replicas (autoscaled)")
    elif kind == "LLMDDisaggEndpoint":
        prefill, decode = disagg_maxima(args, scaling)
        tier = f"llm-d P/D, prefill 1–{prefill} and decode 1–{decode} replicas"
    else:
        tier = "vLLM" + (f", {high} replicas" if high > 1 else "")
    parts = [tier]
    if kind == "LLMDDisaggEndpoint":
        roles = _disagg_role_layouts(
            _disaggregated_for(model, recipe_for(model.architecture or "", model.model_id), o.instance.gpu),
            getattr(args, "tp", None), o.instance.num_gpus)
        if roles and roles["prefill"].label != roles["decode"].label:
            parts.append(f"prefill {roles['prefill'].label} / decode {roles['decode'].label}")
    if shared:
        each = o.amortised_price_usd_h
        parts.append("shares its GPU with up to 3 other models" + (f" (~${each:,.2f}/hr each)" if each else ""))
    if getattr(args, "instance_type", None) and kind == "VLLMEndpoint":
        parts.append(f"pinned to {args.instance_type}")
    recipe = recipe_for(model.architecture or "", model.model_id)
    if recipe is not None:
        words = sp.recipe_words(recipe, model.model_id)
        if recipe.layouts and o.layout.recipe_layout is None and sp.follows_documented_engine(recipe, o.layout):
            words += f", documented for {sp.documented_gpus(recipe)}"   # not for this GPU type
        parts.append(words)
    if getattr(args, "speculative_on", False):
        parts.append(sp.speculative_words(recipe))
    return " · ".join(parts)


def weights_text(vram, o: Option, args, kind: str, shared: bool, model) -> str:
    pool = "gpu-shared" if shared else dedicated_nodepool(o.instance)
    where = ("streamed from the S3 model cache" if getattr(args, "stream_from_cache", False)
             else f"{vram.weights_gb:,.0f} GiB, downloaded from Hugging Face"
             + (" to the node's local NVMe" if pool == "gpu-large" else ""))
    if kind == "LLMDDisaggEndpoint" and _disagg_pools(model, args):
        return f"{where} · gpu-prefill and gpu-decode pools"
    return where + (f" · {pool} pool" if pool != "gpu-inference" else "")


def _disagg_pools(model, args) -> bool:
    from .render import PD_SPLIT_MIN_PARAMS
    return model.params >= PD_SPLIT_MIN_PARAMS


# --------------------------------------------------------------------------- #
# Warnings: only what the operator must act on or should know first          #
# --------------------------------------------------------------------------- #

def warnings(model, vram, best: Option, o: Option, args, price_src: str, kind: str, scaling) -> list[str]:
    inst = o.instance
    out = [deploy_problem(model, args.quant, args.kv_quant, short=True) or "", best.quant_warning or ""]
    if o.over_price_ceiling:
        out.append(f"{sp.money(o.price_usd_h)} exceeds --max-price ${args.max_price:,.2f}/hr: nothing cheaper fits.")
    if inst.needs_capacity_block:
        # Scarce, not impossible: B300 launched as Spot in us-west-2 (2026-12-06),
        # B200 did not launch there at all (Spot or On-Demand).
        out.append(f"{inst.name} is often available only through a Capacity Block. If the node does not "
                   f"launch: ./platformctl capacity {inst.name}, then gpu_capacity_reservation_ids in the env's tfvars.")
    if o.no_regional_price:
        out.append(f"{inst.name}: {_no_price_flag(args.region)} (the price shown is {CATALOG_PRICING_REGION}'s).")
    if not o.in_cluster:
        out.append(f"{inst.name} cannot be launched by this cluster (the gpu-inference NodePool requires "
                   f"{nodepool_refusal(inst, 'gpu-inference')}): the pod would stay Pending.")
    out.append(getattr(args, "quota_note", ""))
    if "⚠" in price_src:
        out.append(f"Prices are the static {CATALOG_PRICING_REGION} list, not {args.region}'s: "
                   f"--refresh-prices with AWS credentials.")
    out += weights_warnings(model, vram, args)
    out += recipe_warnings(model, o, args)
    if kind == "LLMDDisaggEndpoint":
        from . import vllm_recipes
        note = vllm_recipes.lookup_disaggregated_note(model.model_id, inst.gpu)
        if note:
            out.append(f"the recipe's disaggregated rendering is unavailable for {inst.gpu} ({note}); "
                       f"both pools use its common recipe.")
        else:
            disagg = _disaggregated_for(model, recipe_for(model.architecture or "", model.model_id), inst.gpu)
            if disagg is not None and not _disagg_role_layouts(
                    disagg, getattr(args, "tp", None), inst.num_gpus):
                out.append(f"the recipe's pd_cluster layout does not fit {inst.name} with these flags; "
                           f"both pools use the common recipe.")
    out.append(routing_shortfall(o, args, kind, scaling))
    if scaling and scaling[0].slo_unmet:
        out.append(f"No fleet reaches {args.target_tok_s:,.0f} tok/s each: a single user gets "
                   f"~{_speed(o, 1):.0f} on {inst.name}.")
    if kind in ("LLMDEndpoint",) and getattr(args, "min_replicas", None) == 0:
        secs = cold_start_seconds(vram.weights_gb, bool(getattr(args, "stream_from_cache", False)))
        if secs > COLD_START_MAX_S:
            out.append(f"From zero it takes ~{math.ceil(secs / 60)} minutes to start; the router holds a request "
                       f"at most {COLD_START_MAX_S} s ({COLD_START_MAX_S // 60} minutes), so the one that wakes it "
                       f"fails. --min-replicas 1 keeps it warm.")
    out += [w for w in model.warnings if "multi-modal" not in w]
    return out


def routing_shortfall(o: Option, args, kind: str, scaling) -> str:
    """The llm-d tiers size their most replicas for fewer than a round-robin
    fleet needs (render.ROUTING_EFFICIENCY, an assumption): say so when the
    speed at that count falls under the target."""
    if not scaling or not args.target_users or kind == "VLLMEndpoint":
        return ""
    floor = getattr(args, "speed_floor", 0.0) or 0.0
    n, what = serving_replicas(kind, args, scaling)
    speed = fleet_speed(o, args, kind, scaling)
    if floor <= 0 or speed >= floor or scaling[0].slo_unmet:
        return ""
    what = what.removesuffix("s") if n == 1 else what
    return (f"{n} {what} assume{'s' if n == 1 else ''} llm-d's routing saves replicas: at {n} the estimate is "
            f"~{speed:.0f} tok/s each, "
            f"under {floor:.0f}; {scaling[0].replicas} would hold it without that saving.")


def weights_warnings(model, vram, args) -> list[str]:
    if getattr(args, "gated", False) or getattr(model, "gated", False):
        gated = [f"{model.model_id} is gated: the pod needs the hf-token Secret in the inference namespace "
                 f"(--deploy creates it from $HF_TOKEN / --hf-token)."]
    else:
        gated = []
    if getattr(args, "stream_from_cache", False):
        return gated
    if getattr(args, "cache_note", ""):
        return gated + [args.cache_note]
    if vram.weights_gb >= STREAM_ADVICE_MIN_GIB and not cache_bucket():
        return gated + [f"{vram.weights_gb:,.0f} GiB are downloaded on every start: ./platformctl cache-model "
                        f"{model.model_id} streams them from S3 instead."]
    return gated


def recipe_warnings(model, o: Option, args) -> list[str]:
    recipe = recipe_for(model.architecture or "", model.model_id)
    if recipe is None:
        from .vllm_recipes import lookup_note
        return [lookup_note(model.model_id), getattr(args, "card_note", "")]
    out = [getattr(args, "gpu_note", ""), *recipe.warnings, getattr(args, "card_note", "")]
    if (recipe.layouts and o.layout.recipe_layout is None and not getattr(args, "gpu_note", "")
            and not sp.follows_documented_engine(recipe, o.layout)):
        documented = ", ".join(f"{lay.gpus}× {gpu.split()[0]} {lay.label}" for gpu, lay in recipe.layouts.items())
        out.append(f"{sp.recipe_words(recipe, model.model_id)} has no documented layout for {o.total_gpus}× {o.instance.gpu} "
                   f"(it documents {documented}): {o.layout.label} is the recommender's own. The table marks the "
                   f"types that follow the recipe.")
    out.append(pick_warning(model, recipe, args))
    return out


def pick_warning(model, recipe, args) -> str:
    """When the recipe ties the model to its GPUs and the pick runs on another
    (choice.recipe_gpu_warning)."""
    from . import choice
    chosen = getattr(args, "choice", None)
    if not chosen or chosen[1] is None:
        return ""
    return choice.recipe_gpu_warning(model, recipe, chosen[1], args.region, getattr(args, "manifest_gpus", ()))


# --------------------------------------------------------------------------- #
# The options table (the pick included, cheapest first), Cheaper              #
# --------------------------------------------------------------------------- #

def _prices(usd_h: float) -> tuple[str, str]:
    """("$63.30", "$46,209"): per hour and per month (730 h)."""
    return f"${usd_h:,.2f}", f"${usd_h * sp.HOURS_PER_MONTH:,.0f}"


def _layout_cell(o: Option) -> str:
    return o.layout.label if o.total_gpus > 1 else "1 GPU"


def _priced_table(entries: list[tuple[float, bool, tuple[str, ...], str]], head: tuple[str, ...],
                  right: set[int], C: type) -> tuple[list[str], bool]:
    """`entries` as (price, is the pick, the cells between the marker and the
    prices, note), sorted by price; the pick marked → and highlighted. A
    "recipe layout" note on every row goes to the section's title instead
    (the second value says so)."""
    entries = sorted(entries, key=lambda e: e[0])
    common = all("recipe layout" in note.split(" · ") for _p, _c, _cells, note in entries)
    body, highlight = [], None
    for n, (price, chosen, cells, note) in enumerate(entries):
        hr, mo = _prices(price)
        parts = [x for x in note.split(" · ") if x and not (common and x == "recipe layout")]
        note = " · ".join((["recommended"] if chosen else []) + parts)
        body.append(("→" if chosen else "", *cells, hr, mo, note))
        if chosen:
            highlight = n
    k = len(head)        # header: "", *head, "" -> the two price columns are k-1 and k
    return sp.table(("", *head, ""), body, right | {k - 1, k}, C, highlight=highlight, strong={k - 1}), common


# --------------------------------------------------------------------------- #
# The options table: the candidates the pick was chosen from (choice.py)      #
# --------------------------------------------------------------------------- #

def candidate_note(c, args, pins: bool) -> str:
    """The tags of a candidate's row: how close its GPU is to the recipe's
    (when the recipe ties the model to its hardware), a group's node count or
    the recipe's layout, and what to check before using it."""
    from . import choice
    notes = []
    if pins and c.closeness is not None:
        notes.append(choice.CLOSENESS_WORDS[c.closeness])
    if c.group is not None:
        notes.append(f"{c.nodes} nodes")
    if not pins and c.recipe_layout:
        notes.append("recipe layout")
    cannot_launch, no_price, no_kernels, over = c.blocked
    if over:
        notes.append("over --max-price")
    if no_kernels:
        notes.append("⚠ no native kernels for this precision")
    o = c.option
    if o is not None and c.fleet is None and o.shared_eligible and o.total_gpus == 1:
        notes.append("can share its GPU")
    if not c.usable:
        floor = getattr(args, "speed_floor", 0.0) or MIN_USABLE_TOK_S
        notes.append("does not reach the speed at any load" if c.fleet is not None else f"under {floor:.0f} tok/s")
    if no_price:
        notes.append(_no_price_flag(args.region))
    if cannot_launch:
        notes.append("this cluster's NodePools cannot launch it")
    if c.instance.needs_capacity_block:
        notes.append("Capacity Block likely")
    return " · ".join(notes)


def candidate_cells(c, args, fleet_mode: bool, shown: Option | None = None,
                    memory: bool = False) -> tuple[float, tuple[str, ...]]:
    """(price, cells) of a candidate's row: type, GPUs, layout, [GPU memory],
    [replicas], tok/s. `shown`: the option as the manifest serves it, for the
    pick."""
    inst = c.instance
    if c.group is not None:
        cells = (f"{c.nodes}× {inst.name}", sp.gpus_text(inst, inst.num_gpus), c.layout)
        need = c.group.per_node_gb / inst.num_gpus
        speed, price, replicas = c.at_load, c.price_usd_h, 1
    else:
        o = shown or c.option
        cells = (inst.name, sp.gpus_text(inst, o.total_gpus), _layout_cell(o))
        need = o.per_gpu_need_gb
        if fleet_mode and c.fleet is not None:
            replicas, speed, price = fleet_view(c.fleet, args)
        else:
            speed, price, replicas = _speed(o, args.users), o.price_usd_h, 1
    if memory:
        cells += (f"{need:.0f}/{inst.vram_gb} GB",)
    if fleet_mode:
        cells += (str(replicas),)
    return price, cells + (f"{speed:,.0f}" if speed > 0 else "?",)


def alternatives_table(args, C: type, *, shown: Option | None = None,
                       everything: bool = False) -> tuple[list[str], bool, int]:
    """(lines, every row runs the recipe's layout, rows) of the options table:
    the pick and its alternatives (choice.alternatives); --verbose
    (`everything`): every distinct candidate up to --limit, with the GPU
    memory each needs."""
    from . import choice
    chosen = getattr(args, "choice", None)
    if not chosen or chosen[1] is None:
        return [], False, 0
    cands, pick, pins = chosen
    rows = choice.alternatives(cands, pick, pins=pins, everything=everything,
                               limit=args.limit if everything else choice.ALTERNATIVES,
                               over_price=not math.isinf(getattr(args, "max_price", math.inf)))
    fleet_mode = args.users > 1 and any(c.fleet is not None for c in rows)
    entries = []
    for c in rows:
        price, cells = candidate_cells(c, args, fleet_mode, shown if c is pick else None, memory=everything)
        note = candidate_note(c, args, pins)
        o = c.option
        if everything and o is not None and c.fleet is None and o.shared_eligible and o.amortised_price_usd_h:
            note = note.replace("can share its GPU", f"can share its GPU, ${o.amortised_price_usd_h:.2f}/hr each")
        entries.append((price, c is pick, cells, note))
    head = (("Instance", "GPUs", "Layout") + (("GPU memory",) if everything else ())
            + (("Replicas", "tok/s each", "fleet $/hr", "fleet $/mo") if fleet_mode else ("tok/s", "$/hr", "$/mo")))
    first = 5 if everything else 4          # the first number column (marker, 3 cells, [memory])
    lines, common = _priced_table(entries, head, {first, first + 1} if fleet_mode else {first}, C)
    return lines, common, len(rows)


def options_note(args, model, rows: int, common: bool) -> str:
    """The Options section's title: how many rows, for what load, and the
    recipe's layouts when every row runs them."""
    if args.users > 1:
        what = f"{rows} serve {args.users:,} users"
    else:
        what = f"{rows} {'fits' if rows == 1 else 'fit'} · {speed_words(args)}"
    recipe = recipe_for(model.architecture or "", model.model_id)
    return what + (f" · layouts from {sp.recipe_words(recipe, model.model_id)}" if common else "")


def fleet_view(s: ScalingRecommendation, args) -> tuple[int, float, float]:
    """(most replicas, tok/s each at the users asked, $/hr at the most) of a
    fleet as its manifest would run it (the llm-d tier sizes its peak with
    the routing efficiency): the pick and the other fleets alike."""
    kind = resolve_kind(pick_tier(args, s.option, [s]), args, [s])
    _low, high = replicas_of(kind, args, [s])
    return high, _speed(s.option, math.ceil(args.users / high)), high * s.option.price_usd_h


def cheaper_line(model, best: Option, args, prices, scaling, C: type) -> str:
    if scaling and args.target_users is not None:
        from .render import _compute_alt_fleet_cost
        if args.quant not in ("bf16", "fp16", "fp32") or model.checkpoint_quant_method:
            return ""
        alt = _compute_alt_fleet_cost(model=model, weight_q="int4", kv_q=args.kv_quant, seq_len=args.seq,
                                      avg_context=args.avg_context or min(1024, args.seq),
                                      target_users=args.target_users, target_tok_s=args.target_tok_s,
                                      utilization=args.utilization, safety_margin=args.safety_margin,
                                      prices=prices or {}, max_price=1e12, num_heads=model.num_heads)
        base = scaling[0].fleet_cost_usd_h
        if alt is None or alt.fleet_cost_usd_h >= base - 1e-6:
            return ""
        what, price, cost = f"{alt.replicas}× {alt.option.instance.name}", alt.fleet_cost_usd_h, base
    else:
        alt = int4_alternative(model, best, args, prices)
        if alt is None:
            return ""
        what, price, cost = alt.instance.name, alt.price_usd_h, best.price_usd_h
    return (f"cheaper: an int4 checkpoint of this model (AWQ/GPTQ) fits {what} at "
            f"{sp.money(price)} ({100 * (1 - price / cost):.0f}% less); run new-model on that checkpoint.")


# --------------------------------------------------------------------------- #
# The whole                                                                   #
# --------------------------------------------------------------------------- #

def speed_words(args) -> str:
    users = max(1, args.users)
    return "tok/s for one user" if users == 1 else f"tok/s each at {users:,} users"


def short_speed(o: Option, vram, args, kind: str, fleet) -> str:
    """The Speed row's first number, for the summary line."""
    if fleet:
        return f"~{fleet_speed(o, args, kind, fleet):.0f} tok/s each at {args.target_users:,} users"
    if args.users > 1:
        return f"~{_speed(o, args.users):.0f} tok/s each at {args.users:,} users"
    return f"~{_speed(o, 1):.0f} tok/s for one user"


def short_cost(o: Option, kind: str, args, fleet) -> str:
    low, high = replicas_of(kind, args, fleet)
    if high == 1:
        return sp.money(o.price_usd_h)
    total = sp.money(o.price_usd_h * high)
    return f"{total} for {high} replicas" if low == high else f"up to {total} at {high} replicas"


def print_summary(model, vram, opts: list[Option], best: Option | None, args: argparse.Namespace, price_src: str,
                  scaling: list[ScalingRecommendation] | None = None, prices=None) -> None:
    C = _palette(_should_use_colour(args))
    out = ["", sp.headline_line(model, args.quant, C)]
    if getattr(args, "_preset_applied", None):
        out.append(f"{C.DIM}--workload {args.workload}: {', '.join(args._preset_applied)}{C.RESET}")
    out.append("")
    if best is None:
        sp.print_lines(out + no_fit_lines(model, args, prices, C))
        return
    fleet = scaling if scaling and args.target_users is not None else None
    o = fleet[0].option if fleet else best
    kind = resolve_kind(pick_tier(args, best, scaling), args, scaling)
    if kind == "LLMDDisaggEndpoint":
        # The decode pool holds the sessions and answers them: its rendered
        # layout is the speed/concurrency the operator will see. (The manifest
        # carries both roles' layouts.)
        from .recommend import apply_deployed_layouts
        o = apply_deployed_layouts(
            [o], recipe_for(model.architecture or "", model.model_id), model, args.quant, args.kv_quant,
            args.users, args.tp, user_args=tuple(_expand_extra_args(list(getattr(args, "extra_arg", None) or []))),
            vram=vram, kind=kind)[0]
    name, path, body, _ = build_endpoint_yaml(kind, model, vram, best, args, scaling)
    shared = "\n  shared: true" in body
    pick = [pick_line(o, kind, args, fleet, price_src, C)]
    if replicas_of(kind, args, fleet)[1] > 1:
        pick += sp.detail("Cost", cost_text(o, kind, args, fleet, price_src), C)
    pick += sp.detail("Speed", speed_text(o, args, kind, fleet), C)
    pick += sp.detail("Context", context_text(model, vram, o, args), C)
    pick += sp.detail("Serving", serving_text(kind, model, o, args, fleet, shared), C)
    pick += sp.detail("Weights", weights_text(vram, o, args, kind, shared, model), C)
    warned = sp.warning_lines(warnings(model, vram, best, o, args, price_src, kind, fleet), C)
    out += sp.section("Recommendation", load_words(args, fleet), pick + warned, C)
    table, common, rows = alternatives_table(args, C, shown=o)
    if table:
        out += [""] + sp.section("Options", options_note(args, model, rows, common), table, C)
    tips = [*tier_tips(model, o, args, kind), sizing_tip(args),
            cheaper_line(model, best, args, prices, fleet, C)]
    tips = [t for t in tips if t]
    if tips:
        out.append("")
        for t in tips:
            out += sp.tip(t, C)
    pick_name = pick_line(o, kind, args, fleet, price_src, _palette(False)).split(" · ")[0][2:]
    summary = sp.summary_line([pick_name, short_cost(o, kind, args, fleet), short_speed(o, vram, args, kind, fleet)],
                              sp.warning_count(warned), C)
    placement = sp.placement_note(kind, o.instance.name, bool(getattr(args, "instance_type", None))
                                  and kind == "VLLMEndpoint", gpus=getattr(args, "manifest_gpus", ()),
                                  max_gpus=getattr(args, "manifest_max_node_gpus", 0))
    out += sp.ending(summary, _deploy_command(args, model.model_id), args, C, (path, body), placement=placement)
    sp.print_lines(out)


def no_fit_lines(model, args, prices, C: type) -> list[str]:
    """What is short, and the concrete ways to fit, briefly."""
    from .catalog import INSTANCES, region_offers
    from .multinode import MAX_NODES
    from .render import single_node_alternatives
    from .vram import estimate_vram
    need = estimate_vram(model, args.quant, args.kv_quant, args.seq, args.batch, 1,
                         avg_context_len=args.avg_context).total_gb
    offered = [i for i in INSTANCES if region_offers(i)]
    if not offered:
        return [f"{C.RED}✗{C.RESET} {args.region} offers none of the catalog's GPU instance types: "
                f"pick another region (--region)."]
    largest = max(offered, key=lambda i: i.total_vram_gb)
    out = [f"{C.RED}✗ Fits no node or group of up to {MAX_NODES} nodes{C.RESET}: it needs ~{need:,.0f} GiB of GPU "
           f"memory; the largest node, {largest.name}, has {largest.total_vram_gb:,} GiB."]
    shown = single_node_alternatives(model, args, prices)
    if not shown:
        out.append("  Point new-model at a smaller or an already-quantized checkpoint.")
        return out
    rows = [(flags, f"{o.instance.name} ({sp.gpus_text(o.instance, o.total_gpus)})", f"${o.price_usd_h:,.2f}",
             "" if ok else "needs an int4 checkpoint (AWQ/GPTQ)") for flags, o, _gb, ok in shown]
    out += sp.table(("Fits with", "on", "$/hr", ""), rows, {2}, C)
    deployable = next((flags for flags, _o, _gb, ok in shown if ok), None)
    if deployable:
        out += ["", f"{C.BOLD}Re-run:{C.RESET} {C.CYAN}./platformctl new-model {model.model_id} {deployable}{C.RESET}"]
    return out
