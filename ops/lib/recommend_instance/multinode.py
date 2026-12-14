"""Sizing and the manifest for a model served across several nodes.

A MultiNodeEndpoint (platform/config/kro/multinode-endpoint.yaml) runs one
model on a group of 2 to 8 identical nodes: tensor parallel over a node's
GPUs, pipeline parallel over the nodes. Its groups are candidates next to the
single nodes (choice.py), and the only ones with --nodes N; among groups, one
that runs the recipe's own multi-node layout comes first (follows_recipe).

When the model's recipe documents tensor parallel across nodes
(multi_node_tp/tep on recipes.vllm.ai) and the group's type has the EFA
bandwidth for an all-reduce on every layer (catalog.TP_ACROSS_NODES_TYPES),
the group follows the recipe instead: tensorParallelSize = every GPU of the
group, pipelineParallelSize 1 (tp_across_nodes).

Only EFA-capable types are offered (catalog.efa_interfaces): between nodes the
pipeline stages exchange activations over the network, and without EFA that
is TCP. Every node of a group is the same type, so the manifest pins it.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass

from .cache import STREAM_ADVICE_MIN_GIB, extra_env_lines
from .catalog import INSTANCES, Instance, dedicated_nodepool, efa_interfaces, nodepool_refusal, region_offers
from .model import ModelSpec
from .precision import FIELD_FLAGS, serving_fields
from .context import AUTO_MAX_MODEL_LEN
from .recipes import (EXPERT_PARALLEL_FLAG, REASONING_PARSER_FLAG, flag_names, gpu_name, recipe_env,
                      recipe_extra_args, recipe_for)
from .vram import VramEstimate

# Up to 8: a model of hundreds of GB fits only 5 or more nodes of a small-GPU
# type (Ergo, 583 GiB, on g6.48xlarge: 8x L4 = 179 GiB per node).
MIN_NODES, MAX_NODES = 2, 8
# Pipeline stages are not perfectly even: the first holds the embeddings and
# the last the LM head. Size each node for this share more than 1/N.
STAGE_IMBALANCE = 1.10
GIB = 1024 ** 3
# Above this (GiB, with 15% slack) a checkpoint may not fit a GPU node's
# default 200 GiB volume next to the images; the single-node path raises
# hfCacheSize at the same point.
LARGE_CHECKPOINT_GIB = 100


@dataclass(frozen=True)
class MultiNodeOption:
    instance:    Instance
    nodes:       int
    per_node_gb: float
    price_usd_h: float           # the whole group

    @property
    def total_gpus(self) -> int:
        return self.instance.num_gpus * self.nodes


def multi_recipe(model: ModelSpec, opt: MultiNodeOption):
    """(the recipe's multi-node rendering for this group, why there is none)."""
    from . import vllm_recipes
    recipe = recipe_for(model.architecture or "", model.model_id)
    return vllm_recipes.multi_node_for(recipe, model.model_id, opt.instance.gpu, opt.nodes)


TP_PP = "multi_node_tp_pp"     # the site's strategy that is MultiNodeEndpoint's own layout
TP_ACROSS = ("multi_node_tp", "multi_node_tep")   # tensor parallel across every GPU of the group


def tp_across_nodes(model: ModelSpec, opt: MultiNodeOption):
    """The recipe's multi_node_tp/tep rendering when the group follows it
    (tensor parallel across every GPU of every node, no pipeline stages),
    else None. Only on a type whose EFA carries an all-reduce per layer
    (catalog.TP_ACROSS_NODES_TYPES), and only when the model's attention
    heads split evenly over all the group's GPUs. A recipe's TP+PP rendering
    wins over it: that is the platform's own layout."""
    from .catalog import TP_ACROSS_NODES_TYPES
    mn, _ = multi_recipe(model, opt)
    if mn is None or mn.strategy not in TP_ACROSS:
        return None
    if opt.instance.name not in TP_ACROSS_NODES_TYPES or model.num_heads % opt.total_gpus:
        return None
    return mn


def expert_parallel(model: ModelSpec, opt: MultiNodeOption) -> bool:
    """Whether the group runs expert parallelism: the recipe's multi-node
    rendering says so when the group follows its layout; else the recipe's
    single-node strategies."""
    mn, _ = multi_recipe(model, opt)
    if mn is not None and (mn.strategy == TP_PP or tp_across_nodes(model, opt) is not None):
        return mn.expert_parallel
    recipe = recipe_for(model.architecture or "", model.model_id)
    return bool(recipe and recipe.expert_parallel)


def follows_recipe(model: ModelSpec, opt: MultiNodeOption) -> bool:
    """Whether the group runs the recipe's own multi-node layout: its
    multi_node_tp_pp with TP = the node's GPUs, or its multi_node_tp/tep as
    tensor parallel across the group (tp_across_nodes). Every other group
    gets recipe_layout_note's warning."""
    mn, _ = multi_recipe(model, opt)
    if mn is None:
        return False
    if mn.strategy == TP_PP:
        return not mn.tp or mn.tp == opt.instance.num_gpus
    return tp_across_nodes(model, opt) is not None


def recipe_layout_note(model: ModelSpec, opt: MultiNodeOption, args: argparse.Namespace) -> str:
    """What the operator should know about the group's layout against the
    model's recipe ("" when the recipe's TP+PP layout is the one deployed, or
    the model has no recipe)."""
    from .catalog import TP_ACROSS_NODES_TYPES
    if recipe_for(model.architecture or "", model.model_id) is None:
        return ""
    mn, why = multi_recipe(model, opt)
    ours = label(deployed(opt, model, args))
    if mn is None:
        return f"{why}: {ours} across nodes is the recommender's own layout for this model."
    if tp_across_nodes(model, opt) is not None:
        return (f"tensor parallel across {opt.nodes} nodes, as the recipe's {mn.strategy}: every layer's "
                f"all-reduce crosses EFA, and its speed is an estimate not measured on this platform.")
    if mn.strategy in TP_ACROSS:
        if opt.instance.name not in TP_ACROSS_NODES_TYPES:
            why_not = (f"{opt.instance.name}'s EFA is too slow for an all-reduce on every layer (types that "
                       f"carry it: {', '.join(sorted(TP_ACROSS_NODES_TYPES))})")
        else:
            why_not = (f"the model's {model.num_heads} attention heads do not split over "
                       f"{opt.total_gpus} GPUs")
        return (f"the recipe's multi-node layout is {mn.strategy} (tensor parallel across every GPU of the "
                f"group), but {why_not}: MultiNodeEndpoint runs {ours} (TP inside a node, PP across nodes) "
                f"with the recipe's flags.")
    if mn.tp and mn.tp != opt.instance.num_gpus:
        return (f"the recipe's {TP_PP} layout runs TP{mn.tp} per node; {ours} on "
                f"{opt.instance.num_gpus} GPUs per node is the recommender's own.")
    return ""


def options(model: ModelSpec, vram: VramEstimate, *, prices: dict, safety_margin: float,
            nodes: int | None = None, instance_type: str | None = None) -> list[MultiNodeOption]:
    """Groups that fit, cheapest first (fewer nodes first at the same price)."""
    out: list[MultiNodeOption] = []
    for inst in INSTANCES:
        if efa_interfaces(inst) == 0 or (instance_type and inst.name != instance_type) or not region_offers(inst):
            continue
        if nodepool_refusal(inst, "gpu-inference") is not None or model.num_heads % inst.num_gpus:
            continue
        for n in ([nodes] if nodes else range(MIN_NODES, MAX_NODES + 1)):
            per_node = vram.total_gb / n * STAGE_IMBALANCE
            host_ok = vram.weights_gb / n + 8 <= inst.mem_gb
            if per_node <= inst.total_vram_gb * (1 - safety_margin) and host_ok:
                price = (prices or {}).get(inst.name) or inst.price_usd_h
                out.append(MultiNodeOption(inst, n, per_node, price * n))
    out.sort(key=lambda o: (o.price_usd_h, o.nodes))
    return out


def deployed(opt: MultiNodeOption, model: ModelSpec, args: argparse.Namespace):
    """The group's layout (layout.Deployed): tensor parallel over a node's GPUs,
    pipeline parallel over the nodes, and the sequences it runs at once
    (--max-num-seqs from the flags the manifest passes, else vLLM's default)."""
    from .layout import KV_CACHE_DTYPE_FLAG, MAX_NUM_SEQS_FLAG, Deployed, _int, flag_value
    from .render import _expand_extra_args
    from .throughput import max_num_seqs
    from .recipes import Layout, flag_names, layout_extra_args
    from .catalog import KV_BYTES
    inst = opt.instance
    recipe = recipe_for(model.architecture or "", model.model_id)
    user = _expand_extra_args(list(getattr(args, "extra_arg", None) or []))
    mn, _note = multi_recipe(model, opt)
    if mn is not None:
        passed = user + layout_extra_args(Layout(tp=inst.num_gpus, extra_args=mn.extra_args, env=mn.env),
                                          flag_names(user))
        source = "the multi-node recipe"
    else:
        passed = user + recipe_extra_args(recipe, flag_names(user),
                                          recipe.layouts.get(inst.gpu) if recipe else None, inst.gpu)
        source = "the manifest's flags"
    seqs = _int(flag_value(passed, MAX_NUM_SEQS_FLAG))
    kv = args.kv_quant
    flagged = flag_value(passed, KV_CACHE_DTYPE_FLAG)
    if flagged in KV_BYTES:
        kv = flagged
    # Tensor parallel across every GPU of the group (the recipe's
    # multi_node_tp/tep, see tp_across_nodes), else TP inside a node and PP
    # across nodes.
    across = tp_across_nodes(model, opt) is not None
    return Deployed(tp=opt.total_gpus if across else inst.num_gpus, pp=1 if across else opt.nodes,
                    max_seqs=seqs or max_num_seqs(inst),
                    max_seqs_source=source if seqs else "vLLM's default",
                    kv_quant=kv)


def label(lay) -> str:
    """Across nodes the pipeline comes first: "PP2 × TP8", "PP2"; tensor
    parallel across the nodes without pipeline stages: "TP16"."""
    return " × ".join(([f"PP{lay.pp}"] if lay.pp > 1 else []) + ([f"TP{lay.tp}"] if lay.tp > 1 else [])) or "1 GPU"


def check_request(args: argparse.Namespace) -> str | None:
    """Why a group of nodes cannot be served as asked; None when it can.

    Applies to --nodes and to the automatic fallback alike: a flag the
    MultiNodeEndpoint cannot honour is refused, never dropped."""
    nodes = getattr(args, "nodes", None)
    asked = f"--nodes {nodes}" if nodes is not None else "this model needs several nodes, and"
    if nodes is not None and not MIN_NODES <= nodes <= MAX_NODES:
        return f"--nodes {nodes}: a model is served across {MIN_NODES} to {MAX_NODES} nodes"
    if args.tier not in ("auto", "vllm"):
        return (f"{asked} --tier {args.tier}: a multi-node model is served by vLLM itself "
                f"(MultiNodeEndpoint); the llm-d tiers run on one node per replica")
    if getattr(args, "min_replicas", None) is not None:
        return (f"{asked} --min-replicas: a multi-node model runs as one group with a fixed replica "
                f"count and does not scale to zero (llm-d tier only, one node per replica)")
    if getattr(args, "tp", None) is not None:
        return (f"{asked} --tp {args.tp}: across nodes tensor parallelism is each node's GPU count "
                f"and pipeline parallelism the node count; pick the GPUs with --instance-type instead")
    if args.instance_type:
        inst = next((i for i in INSTANCES if i.name == args.instance_type), None)
        if inst is not None and efa_interfaces(inst) == 0:
            return (f"--instance-type {args.instance_type} has no EFA: across nodes the model's pipeline "
                    f"stages talk over the network. Pick a type with EFA, e.g. g6.8xlarge or p5en.48xlarge.")
    return None


def worker_memory(vram: VramEstimate, opt: MultiNodeOption, args: argparse.Namespace) -> str:
    """The pod's memory request: --worker-memory, else this node's share of the weights + 8 GiB."""
    override = getattr(args, "worker_memory", None)
    if override:
        from .render import _valid_quantity
        return _valid_quantity(override, "--worker-memory")
    return f"{max(16, math.ceil(vram.weights_gb / opt.nodes + 8))}Gi"


def build_yaml(model: ModelSpec, vram: VramEstimate, opt: MultiNodeOption,
               args: argparse.Namespace) -> tuple[str, str, str, str]:
    """(name, path, body, commit message) of the MultiNodeEndpoint."""
    from .paths import KIND_DIR, is_valid_hf_model_id, is_valid_model_name
    from .render import _expand_extra_args, _valid_parser_name, _yaml_scalar, model_name_from_id, tool_call_parser_for

    name = model_name_from_id(model.model_id)
    if not is_valid_hf_model_id(model.model_id) or not is_valid_model_name(name):
        sys.exit(f"error: refusing to emit a manifest for {model.model_id!r} (not a safe model id / name).")
    inst = opt.instance
    recipe = recipe_for(model.architecture or "", model.model_id)
    mn, _mn_note = multi_recipe(model, opt)
    across = tp_across_nodes(model, opt)
    per_gpu = opt.per_node_gb / inst.num_gpus
    lines = [
        "apiVersion: kro.run/v1alpha1",
        "kind: MultiNodeEndpoint",
        "metadata:",
        f"  name: {name}",
        "  namespace: inference",
        "spec:",
        f'  model: "{model.model_id}"',
    ]
    image = getattr(args, "vllm_image", None) or (recipe.image if recipe else "")
    if image:
        origin = "set via --vllm-image" if getattr(args, "vllm_image", None) else "from the model's recipe"
        lines.append(f'  image: "{image}"   # {origin}')
    lines += [
        *([f"  nodes: {opt.nodes}              # one pod per node",
           f"  gpuCount: {inst.num_gpus}           # GPUs per node",
           f"  tensorParallelSize: {opt.total_gpus}   # across every GPU of the group, as the recipe's {across.strategy}",
           "  pipelineParallelSize: 1"] if across else
          [f"  nodes: {opt.nodes}              # one pod per node; pipeline parallel across them",
           f"  gpuCount: {inst.num_gpus}           # GPUs per node; tensor parallel inside a node"]),
        f"  instanceType: {inst.name}   # every node of a group the same type",
        f"  efaPerNode: {efa_interfaces(inst)}         # all the type's EFA interfaces",
        f"  maxModelLen: {getattr(args, 'max_model_len', None) or args.seq}"
        + (_AUTO_COMMENT if getattr(args, "max_model_len", None) == AUTO_MAX_MODEL_LEN else ""),
        f"  minVramPerGpuGiB: {min(int(inst.vram_gb), max(1, math.ceil(per_gpu * 1.15)))}",   # never above the chosen GPU
        *([f"  gpuNames: [{gpu_name(inst.gpu)}]   # a GPU type the model's recipe documents"]
          if gpu_name(inst.gpu) in getattr(args, "gpu_names", ()) else []),
        f'  workerMemory: "{worker_memory(vram, opt, args)}"',
    ]
    from .render import worker_cpu_line
    streamed = bool(getattr(args, "stream_from_cache", False))
    cpu_line = worker_cpu_line("MultiNodeEndpoint", inst.num_gpus, 1, inst.vcpu, args,
                               streams_large=streamed and vram.weights_gb >= STREAM_ADVICE_MIN_GIB)
    if cpu_line:
        lines.append(cpu_line)
    extra = _expand_extra_args(list(getattr(args, "extra_arg", None) or []))
    user_flags = flag_names(extra)
    if expert_parallel(model, opt) and EXPERT_PARALLEL_FLAG not in user_flags:
        lines.append("  expertParallel: true   # from the model's recipe")
    if getattr(args, "stream_from_cache", False):
        lines.append("  streamFromCache: true   # weights streamed from the S3 model cache into GPU memory")
    elif vram.weights_gb * 1.15 > 1000:
        lines.append(f'  hfCacheSize: "{math.ceil(vram.weights_gb * 1.15)}Gi"   # each node stages the whole checkpoint')
    override = getattr(args, "tool_call_parser", None)
    if override is not None:
        parser = "" if override.strip().lower() in ("", "none") else _valid_parser_name(override.strip(), "--tool-call-parser")
    elif recipe and recipe.tool_call_parser:
        parser = recipe.tool_call_parser
    else:
        parser = tool_call_parser_for(model.architecture, getattr(model, "special_tokens", None))
    if parser:
        lines.append(f"  toolCallParser: {parser}")
    if recipe and recipe.reasoning_parser and REASONING_PARSER_FLAG not in user_flags:
        lines.append(f"  reasoningParser: {recipe.reasoning_parser}   # from the model's recipe")
    emitted: set[str] = set()
    for fname, value in serving_fields(model, args.quant, args.kv_quant).items():
        if FIELD_FLAGS[fname] not in user_flags:
            lines.append(f"  {fname}: {value}")
            emitted.add(FIELD_FLAGS[fname])
    # A recipe layout's flags and environment are its GPU type's (the MoE kernel
    # on H200 is Marlin, on B300 DeepGEMM). With a multi-node TP+PP rendering
    # the recipe's own strategy flags/environment replace the single-node
    # layout's; otherwise the single-node GPU layout's flags still apply, but
    # the group's parallelism is its own.
    if mn is not None:
        from .recipes import Layout, layout_extra_args
        extra = [*extra, *layout_extra_args(Layout(tp=inst.num_gpus, extra_args=mn.extra_args, env=mn.env),
                                            user_flags | emitted)]
        # The rendering's environment on top of the recipe's own (its image's
        # CUDA libraries, the per-GPU environment).
        env = tuple({**dict(recipe_env(recipe, None, inst.gpu)), **dict(mn.env)}.items())
    else:
        gpu_layout = recipe.layouts.get(inst.gpu) if recipe else None
        extra = [*extra, *recipe_extra_args(recipe, user_flags | emitted, gpu_layout, inst.gpu)]
        env = recipe_env(recipe, gpu_layout, inst.gpu)
    if extra:
        lines.append("  extraArgs:   # raw vLLM flags appended to `vllm serve`")
        lines += [f"    - {_yaml_scalar(a)}" for a in extra]
    lines += extra_env_lines(vram.weights_gb, env,
                             streamed=streamed, pod_weights_gb=vram.weights_gb / opt.nodes)
    path = f"{KIND_DIR['MultiNodeEndpoint']}/{name}.yaml"
    return name, path, "\n".join(lines) + "\n", f"feat: deploy {name} (MultiNodeEndpoint, {opt.nodes} nodes)"


_AUTO_COMMENT = "   # the model's full window when the KV cache holds it, else the most it holds (vLLM fits it)"


def print_recommendation(model: ModelSpec, vram: VramEstimate, opt: MultiNodeOption,
                         args: argparse.Namespace, forced: bool, prices: dict | None = None,
                         price_src: str = "") -> None:
    from .render import _deploy_command, print_alternatives, single_node_alternatives
    from .ux import _fmt_monthly, _palette, _should_use_colour
    from .decision import _row, bullets
    from .throughput import per_user_tok_s
    if not getattr(args, "verbose", False):
        from .multinode_summary import print_summary
        print_summary(model, vram, opt, args, forced, prices, price_src)
        return
    from . import summary_parts as sp
    from .render import _captured, _dedent
    from .render_summary import load_words, sizing_tip
    C = _palette(_should_use_colour(args))
    inst = opt.instance
    why = "as asked with --nodes" if forced else "no single node holds it"
    out = ["", sp.headline_line(model, args.quant, C), ""]
    rec = [f"{C.GREEN}✓{C.RESET} {C.BOLD}{opt.nodes}× {inst.name}{C.RESET} — one copy of the model across "
           f"{opt.nodes} nodes ({why}), {opt.total_gpus}× NVIDIA {inst.gpu}"]
    step = group_step(opt, model, args)
    speed = per_user_tok_s(0.0, max(1, getattr(args, "users", 1)), step)
    users = max(1, getattr(args, "users", 1))
    rec += _row("Cost", f"${opt.price_usd_h:,.2f}/hr for the {opt.nodes} nodes · "
                        f"~{_fmt_monthly(opt.price_usd_h)}/month", C)
    from .decision import _band
    rec += _row("Speed", f"~{speed:.0f} tok/s " + ("for one user" if users == 1 else f"per user with {users:,} users")
                + f" ({_band()})"
                + " (an estimate: layouts across nodes are the least measured)", C)
    rec += _row("Users", "one copy of the model (replicas: 1); raise replicas, up to 3 (one per zone), for more", C)
    if getattr(args, "max_model_len", None) == AUTO_MAX_MODEL_LEN:
        from .multinode_summary import held_tokens
        held = held_tokens(model, vram, opt, args)
        ctx = (f"the model's full window, {model.max_position:,} tokens per request" if held >= model.max_position
               else f"about {held:,} of the model's {model.max_position:,} tokens per request (what the GPU "
                    f"memory holds; vLLM sets the exact value at start)")
    else:
        ctx = f"{args.seq:,} tokens per request (--seq)"
    rec += _row("Context", ctx, C)
    rec += _row("GPUs", f"{inst.num_gpus}x {inst.gpu} per node x {opt.nodes} nodes · the model split: "
                        + (f"tensor parallel across all {opt.total_gpus} GPUs of the {opt.nodes} nodes · "
                           if tp_across_nodes(model, opt) is not None else
                           f"{inst.num_gpus} GPUs per node (tensor parallel) x {opt.nodes} nodes (pipeline parallel) · ")
                        + f"~{opt.per_node_gb:,.0f} of {inst.total_vram_gb:,} GB used per node · "
                        f"{efa_interfaces(inst)} EFA interface(s) per node", C)
    warn: list[str] = []
    if opt.price_usd_h > args.max_price:
        warn.append(f"${opt.price_usd_h:,.2f}/hr exceeds --max-price ${args.max_price:,.2f}/hr: no group of "
                    f"nodes holds the model for less.")
    if inst.needs_capacity_block:
        warn.append(f"{inst.name} usually comes through a Capacity Block: ./platformctl capacity {inst.name} "
                    f"--count {opt.nodes}")
    if getattr(args, "quota_note", ""):
        warn.append(args.quota_note)
    note = recipe_layout_note(model, opt, args)
    if note:
        warn.append(note[0].upper() + note[1:]
                    + ("" if multi_recipe(model, opt)[0] else
                       " Prefer a region with a single node that holds it (./platformctl capacity <type>)."))
    if getattr(args, "gpu_note", ""):
        warn.append(args.gpu_note)
    from .multinode_summary import group_warnings
    warn += [w for w in group_warnings(model, args) if w]
    if not getattr(args, "stream_from_cache", False) and dedicated_nodepool(inst) != "gpu-large" \
            and vram.weights_gb * 1.15 > LARGE_CHECKPOINT_GIB:
        warn.append(f"Each node downloads the whole {vram.weights_gb:,.0f} GiB checkpoint to its disk, so tfvar "
                    f"gpu_node_volume_size_gib must hold it (default 200). Better: ./platformctl cache-model "
                    f"{model.model_id}, then run new-model again to stream it.")
    rec += bullets(warn, C, C.YELLOW)
    if gpu_name(inst.gpu) in getattr(args, "gpu_names", ()):
        rec.append(f"  {C.DIM}GPU type: {gpu_name(inst.gpu)}, which the model's recipe documents (gpuNames); "
                   f"Karpenter picks the instance.{C.RESET}")
    if getattr(args, "stream_from_cache", False):
        rec.append(f"  {C.DIM}Weights: streamed from the S3 model cache; each node reads its own pipeline stage.{C.RESET}")
    elif dedicated_nodepool(inst) == "gpu-large":
        rec.append(f"  {C.DIM}Weights: each node downloads the checkpoint to its local NVMe (gpu-large pool).{C.RESET}")
    out += sp.section("Recommendation", f"{load_words(args, None)} · {opt.nodes} nodes", rec, C)
    from .render_summary import alternatives_table, options_note
    table, common, rows = alternatives_table(args, C, everything=True)
    if table:
        out += [""] + sp.section("Options", options_note(args, model, rows, common), table, C)
    if not forced:
        # A smaller precision or context may fit one node, usually for less.
        shown = single_node_alternatives(model, args, prices)
        if shown:
            lines = _dedent(_captured(print_alternatives, shown, model, C, heading="Or on one node:"), 2)
            out += [""] + sp.section("On one node", "a smaller precision or context", lines[1:], C)
    tips = [sizing_tip(args)]
    tips = [t for t in tips if t]
    if tips:
        out.append("")
        for t in tips:
            out += sp.tip(t, C)
    name, path, body, _ = build_yaml(model, vram, opt, args)
    out += ["", sp.summary_line([f"{opt.nodes}× {inst.name}", sp.money(opt.price_usd_h),
                                 f"~{speed:.0f} tok/s " + ("for one user" if users == 1 else f"each at {users:,} users")],
                                len(warn), C)]
    placement = sp.placement_note("MultiNodeEndpoint", inst.name, True, opt.nodes)
    if not getattr(args, "deploy", False):
        out += [""] + sp.manifest_block(path, body, C)
        out += [""] + sp.next_lines(_deploy_command(args, model.model_id), C, manifest_shown=True, verbose_hint="",
                                    placement=placement)
        out.append(f"        {C.DIM}remove it later: ./platformctl new-model --undeploy {name}{C.RESET}")
    else:
        out += [""] + sp._note_lines(placement, C)
    sp.print_lines(out)


def group_step(opt: MultiNodeOption, model: ModelSpec, args: argparse.Namespace):
    """The group's decode step (throughput.StepProfile) on its deployed layout."""
    from dataclasses import replace

    from .throughput import step_profile
    lay = deployed(opt, model, args)
    step = step_profile(opt.instance, model, args.quant, lay.kv_quant, tp=lay.tp, pp=lay.pp,
                        nodes=opt.nodes if lay.tp > opt.instance.num_gpus else 1,
                        context=getattr(args, "avg_context", None) or 1024,
                        expert_parallel=expert_parallel(model, opt),
                        input_tokens=getattr(args, "input_tokens", 0), output_tokens=getattr(args, "output_tokens", 0))
    return replace(step, max_seqs=lay.max_seqs)
