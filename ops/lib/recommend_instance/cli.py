"""Command-line entrypoint: argument parsing and orchestration."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys

from . import __doc__ as _PKG_DOC
from . import cache, choice, mistral_params, multinode, quotas, speculative
from .catalog import INSTANCES, KV_BYTES, TP_DEGREES, WEIGHT_BYTES, nodepool_refusal, set_region_offerings
from .model import fetch_model
from .precision import deploy_problem, resolve_weight_quant
from .paths import is_valid_hf_model_id, is_valid_image_ref, is_valid_instance_type
from .pricing import detect_region, resolve_offerings, resolve_prices
from . import context
from .recipes import documented_gpus, drop_unsupported, recipe_for
from .vllm_support import explain, unsupported_reason
from .recommend import apply_deployed_layouts, find_options, host_memory_required_gib
from .render import choice_json, print_human, print_json
from .scaling import (
    DEFAULT_INPUT_TOKENS,
    DEFAULT_OUTPUT_TOKENS,
    DEFAULT_TARGET_TOK_S,
    MIN_USABLE_TOK_S,
    DEFAULT_UTILIZATION_FACTOR,
    WORKLOAD_PRESETS,
    ScalingRecommendation,
    compute_scaling,
)
from .vram import estimate_vram

# build_parser() reads module-level __doc__ to build the --help epilog; rebind it to the
# package docstring (which carries the Examples section) so --help is unchanged.
__doc__ = _PKG_DOC


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    """The `new-model` argument parser (no side effects: parsing only)."""
    p = argparse.ArgumentParser(
        description="Recommend EC2 GPU instances for serving an LLM on EKS.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # platformctl checks the kubectl context and the git branch when it sees
        # --deploy, --undeploy or --status: an abbreviation (--dep) must not get
        # past that check.
        allow_abbrev=False,
        epilog=__doc__.split("Examples:", 1)[1] if "Examples:" in (__doc__ or "") else "",
    )
    p.add_argument("model", nargs="?", default=None,
                   help="HuggingFace model ID (e.g. google/gemma-3-4b-it). "
                        "Not required with --undeploy.")
    p.add_argument("--quant", choices=sorted(WEIGHT_BYTES), default=None,
                   help="Weights precision to size for (default: the checkpoint's own format "
                        "when it is already quantized, else bf16). On an unquantized checkpoint "
                        "fp8 is applied by vLLM while loading; other formats need a pre-quantized "
                        "checkpoint and are shown as a what-if.")
    p.add_argument("--kv-quant", choices=sorted(KV_BYTES),
                   default="fp16", help="KV cache quantisation (default: fp16)")
    p.add_argument("--seq", type=int, default=None,
                   help="Pin the context length (maxModelLen) and size the instance for it. Default: the "
                        "model's full window, as much as the node's KV cache holds (maxModelLen: -1, vLLM "
                        "fits it at start); the instance is sized for 8192 tokens (or the window, if shorter).")
    p.add_argument("--workload", choices=sorted(WORKLOAD_PRESETS),
                   default=None,
                   help="Workload preset that fills sensible defaults for "
                        "--avg-context, --target-tok-s, and --users. "
                        "Override any individual field by setting it explicitly. "
                        "Choices: " + ", ".join(
                            f"{k}={v['description']}"
                            for k, v in WORKLOAD_PRESETS.items()
                        ))
    p.add_argument("--avg-context", type=int, default=None,
                   help="Typical input+output tokens per active sequence (default: --seq // 4). "
                        "Used for concurrency calculations to reflect PagedAttention reality "
                        "(KV is allocated per token in flight, not reserved up to max_model_len). "
                        "Set equal to --seq for worst-case concurrency sizing.")
    p.add_argument("--batch", type=int, default=1,
                   help="Batch size per step (default: 1)")
    p.add_argument("--users", type=int, default=None,
                   help="Total concurrent users to serve (default: 1). "
                        "If one instance can handle all users, recommends a single instance. "
                        "Otherwise, sizes a fixed-replica VLLMEndpoint; use --tier llm-d for autoscaling.")
    p.add_argument("--tp", type=int, choices=TP_DEGREES,
                   help="Pin tensor-parallel degree (1|2|4|8). Default: consider all.")
    p.add_argument("--instance-type", default=None, metavar="TYPE",
                   help="Pin the exact EC2 instance type for the emitted "
                        "VLLMEndpoint (e.g. g6.2xlarge), overriding Karpenter's "
                        "cheapest-fit choice. Placement becomes deterministic: "
                        "the pod stays Pending if that type is unavailable "
                        "rather than falling back to a larger, pricier node. "
                        "Must have enough GPUs for the chosen gpuCount and be "
                        "allowed by the gpu-inference NodePool. vllm tier only "
                        "(ignored for the llm-d tiers).")
    p.add_argument("--region", default=None,
                   help="AWS region for pricing (default: $AWS_REGION, $AWS_DEFAULT_REGION, "
                        "boto3 session, or us-east-1)")
    p.add_argument("--max-price", type=float, default=None,
                   help="Per-hour price ceiling in USD. Options above are still shown "
                        "but flagged (default: no ceiling)")
    p.add_argument("--refresh-prices", action="store_true",
                   help="Ignore cached prices and refetch from AWS Pricing API")
    p.add_argument("--in-cluster-only", action="store_true",
                   help="Only show instances allowed by this cluster's Karpenter NodePools")
    p.add_argument("--safety-margin", type=float, default=0.10,
                   help="Leave this fraction of GPU VRAM unused (default: 0.10)")
    p.add_argument("--limit", type=int, default=10,
                   help="Max options to display (default: 10)")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p.add_argument("--verbose", action="store_true",
                   help="Print pricing API fallbacks and other diagnostics to stderr")
    p.add_argument("--utilization", type=float, default=DEFAULT_UTILIZATION_FACTOR,
                   help=f"Fraction of each node's concurrent-request capacity to plan for "
                        f"(default: {DEFAULT_UTILIZATION_FACTOR}: --users is the peak). "
                        f"Lower leaves headroom above --users, e.g. 0.8.")
    p.add_argument("--target-tok-s", type=float, default=None,
                   help="Per-user decode throughput SLO in fleet mode (default: disabled). "
                        "When set, caps per-instance concurrency so each user meets this "
                        "throughput — forces escalation to faster GPUs if needed.")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                   help="HuggingFace token (also $HF_TOKEN). Required for gated models.")
    p.add_argument("--tool-call-parser", default=None, metavar="NAME",
                   help="Override the vLLM tool-call parser written to the manifest "
                        "(toolCallParser field -> --enable-auto-tool-choice "
                        "--tool-call-parser NAME). Default: auto-detected from the "
                        "model architecture. Pass 'none' to force chat-only (disable "
                        "tool calling).")
    p.add_argument("--worker-memory", default=None, metavar="SIZE",
                   help="Override the auto-computed workerMemory (container memory "
                        "request/limit), e.g. 120Gi. The auto value (~weights+4Gi) can "
                        "be too low for high tensor-parallel degrees (many worker procs "
                        "+ torch.compile spike) and cause an OOMKill (exit 137).")
    p.add_argument("--speculative", choices=speculative.MODES, default="auto",
                   help="The recipe's speculative decoding (a draft model): auto (default) uses it where "
                        "the step model expects a gain at --users; on / off always / never.")
    p.add_argument("--worker-cpu", default=None, metavar="CORES",
                   help="Override workerCpu (the vLLM container's CPU request/limit), e.g. 48. "
                        "Default: a core per busy vLLM process (one per GPU, one per "
                        "data-parallel rank, the front end), when that is more than the "
                        "serving kind's default, at most what the node gives one pod.")
    p.add_argument("--vllm-image", default=None, metavar="IMAGE",
                   help="This model's vLLM serving image (written as `image` in the manifest), "
                        "e.g. a vendor build for an architecture no vLLM release supports yet. "
                        "Default: the model's recipe, else the platform's image.")
    p.add_argument("--no-stream", action="store_true",
                   help="Download the weights even when the model is in the S3 model cache "
                        "(default: a cached model is streamed from S3 into GPU memory).")
    p.add_argument("--use-card-flags", action="store_true",
                   help="For a model without a recipe: add the vLLM flags its model card's `vllm serve` command "
                        "passes to extraArgs (only flags vLLM accepts; never --trust-remote-code, which you add "
                        "with --extra-arg after reading the model's code). Without it they are only shown.")
    p.add_argument("--extra-arg", action="append", default=None, metavar="ARG",
                   dest="extra_arg",
                   help="Append raw token(s) to the endpoint's extraArgs (verbatim to "
                        "`vllm serve`). Two forms, mixable/repeatable:\n"
                        "  1) A JSON array of tokens (cleanest for several flags), e.g. "
                        "--extra-arg '[\"--reasoning-parser\",\"qwen3\",\"--kv-cache-dtype\",\"fp8\",\"--enable-prefix-caching\"]' "
                        "— expanded in order.\n"
                        "  2) A single literal token; repeat the flag for more. For tokens "
                        "starting with a dash use the = form so argparse doesn't treat them "
                        "as options, e.g. --extra-arg=--kv-cache-dtype --extra-arg=fp8. "
                        "A JSON object value (e.g. a --speculative-config payload) is kept "
                        "as one literal token, not expanded.")
    p.add_argument("--nodes", type=int, default=None, metavar="N",
                   help="Serve the model across N nodes (2 to 8) as a MultiNodeEndpoint: tensor "
                        "parallel inside a node, pipeline parallel across them, EFA between them. "
                        "Default: groups of nodes are weighed next to single nodes, and one is "
                        "the pick when it serves best.")
    # "auto" is not a tier: it is what leaving --tier out means, and stays
    # accepted for commands that spell it out.
    p.add_argument("--tier", choices=["auto", "vllm", "llm-d", "llm-d-disagg"], default="auto",
                   metavar="{vllm,llm-d,llm-d-disagg}",
                   help="Serving CRD to emit: vllm=VLLMEndpoint, llm-d=LLMDEndpoint "
                        "(autoscaling / scale to zero), llm-d-disagg=LLMDDisaggEndpoint "
                        "(prefill/decode split, requires the model's pd_cluster recipe). "
                        "Left out: VLLMEndpoint (a fixed replica count with --users), or "
                        "LLMDEndpoint when --min-replicas is given.")
    p.add_argument("--min-replicas", type=int, default=None, metavar="N",
                   help="llm-d tier only (implies --tier llm-d): the fewest replicas "
                        "KEDA keeps running. 0 = scale to zero: after 10 minutes "
                        "without requests the model stops and its GPU node is "
                        "removed; the next request waits while the model starts "
                        "again (a few minutes). Default 1.")
    p.add_argument("--deploy", action="store_true",
                   help="Write the recommended endpoint YAML under workloads/, then "
                        "git commit + push so ArgoCD deploys it (instead of only "
                        "printing the snippet).")
    p.add_argument("--undeploy", metavar="NAME", default=None,
                   help="Delete the model's <NAME>.yaml (found recursively under "
                        "workloads/models/ or in "
                        "workloads/scale-models/) and git commit + push so ArgoCD "
                        "removes the model (and LiteLLM deregisters it). Operates on "
                        "the file by name — no model lookup; the positional model arg "
                        "is not required with --undeploy.")
    p.add_argument("--show-manifest", action="store_true",
                   help="Print the generated manifest after the recommendation (--deploy always shows it "
                        "before it asks).")
    p.add_argument("--yes", "-y", action="store_true",
                   help="Skip the confirmation prompt for --deploy/--undeploy.")
    p.add_argument("--wait", action=argparse.BooleanOptionalAction, default=None,
                   help="With --deploy: follow the rollout (ArgoCD, the GPU node, the image, the weights) until "
                        "the model answers a test request, or say why it is stuck and what to do. Default: in a "
                        "terminal. --no-wait returns after the push. Exit code 3: stuck, 4: still starting.")
    p.add_argument("--status", metavar="NAME", default=None,
                   help="Follow a deployed model (its manifest's name) until it answers, or say why it is "
                        "stuck. No model lookup; the positional model is not needed.")

    # --- Amazon Bedrock enrollment (--source bedrock) ------------------------ #
    # A Bedrock model runs in AWS — no GPU sizing. These flags drive a separate
    # code path (recommend_instance/bedrock.py) that lists/resolves models from
    # the live Bedrock APIs and emits a BedrockModel CR.
    p.add_argument("--source", choices=["huggingface", "bedrock"], default="huggingface",
                   help="Model source. 'huggingface' (default): self-host on GPUs "
                        "(the sizing path). 'bedrock': enroll a managed Amazon "
                        "Bedrock model (no GPUs) via a BedrockModel CR.")
    p.add_argument("--list-available-models", action="store_true",
                   help="With --source bedrock: list the Bedrock models invokable "
                        "in this region (alias, invocation id, pricing) and exit.")
    p.add_argument("--model-name", default=None, metavar="ALIAS",
                   help="With --source bedrock: override the LiteLLM alias "
                        "(default: derived from the model id, e.g. 'nova-lite').")
    p.add_argument("--input-cost", type=float, default=None, metavar="USD_PER_TOKEN",
                   help="With --source bedrock: override input $/token (e.g. for "
                        "partitions the AWS Price List API doesn't cover, like ESC).")
    p.add_argument("--output-cost", type=float, default=None, metavar="USD_PER_TOKEN",
                   help="With --source bedrock: override output $/token. See --input-cost.")
    return p


# Flags the manifest always sets, and where to set them instead.
_MANAGED_FLAGS = {
    "--max-model-len": "use --seq N (or omit it: the model's full window)",
    "--tensor-parallel-size": "use --tp N", "-tp": "use --tp N",
    "--pipeline-parallel-size": "use --nodes N (pipeline parallel across nodes)", "-pp": "use --nodes N",
    "--tool-call-parser": "use --tool-call-parser NAME",
    "--served-model-name": "the platform names the model after its Hugging Face id",
    "--model": "the model is new-model's first argument",
    "--host": "the platform serves on its own host and port", "--port": "the platform serves on its own port",
}
_ENCODER = re.compile(r"(ForMaskedLM|ForSequenceClassification|ForTokenClassification|ForQuestionAnswering"
                      r"|ForMultipleChoice)$")
_ENCODER_MODELS = frozenset({"BertModel", "RobertaModel", "XLMRobertaModel", "DistilBertModel", "MPNetModel",
                             "NomicBertModel", "ModernBertModel", "DebertaV2Model", "ElectraModel",
                             "CamembertModel", "T5EncoderModel"})


def _managed_extra_arg(raw: list | None) -> tuple[str, str] | None:
    from .render import _expand_extra_args
    for tok in _expand_extra_args(list(raw or [])):
        name = tok.split("=", 1)[0]
        if name in _MANAGED_FLAGS:
            return name, _MANAGED_FLAGS[name]
    return None


def _encoder_model(architecture: str) -> str:
    """What the architecture is when it is not a generative model ("" when it is)."""
    if architecture in _ENCODER_MODELS:
        return "an encoder (embedding) model"
    if _ENCODER.search(architecture):
        return "a classification or masked-language model (an encoder, used for embeddings)"
    return ""


def _no_fit_on_pinned(args, inst, vram, opts, model, prices) -> str:
    """Why the model does not fit the --instance-type, and the ways to fit."""
    if opts:
        where = f"drop --instance-type (the cheapest type that fits: {opts[0].instance.name}, " \
                f"${opts[0].price_usd_h:,.2f}/hr)"
    else:
        group = multinode.options(model, vram, prices=prices, safety_margin=args.safety_margin)
        where = (f"drop --instance-type (it fits {group[0].nodes}× {group[0].instance.name}, "
                 f"${group[0].price_usd_h:,.2f}/hr)" if group else "drop --instance-type")
    return (f"error: {args.model} does not fit on {args.instance_type}: it needs ~{vram.total_gb:,.0f} GiB of GPU "
            f"memory ({vram.weights_gb:,.0f} GiB of {args.quant} weights, sized for {args.seq:,} tokens), and "
            f"{args.instance_type} has {inst.total_vram_gb:,} GiB ({inst.num_gpus}× {inst.gpu}).\n"
            f"  To fit: {where}; a larger type; a smaller --quant or checkpoint; or a shorter --seq.")


def _serve_multinode(model, vram, args, prices, *, forced: bool, price_src: str = "",
                     chosen: "choice.Candidate | None" = None) -> int:
    """Recommend (and with --deploy, commit) a MultiNodeEndpoint: `chosen`,
    the pick among every candidate (main), or with --nodes / a pinned type no
    single node of holds the model, the pick among those groups."""
    problem = multinode.check_request(args)
    if problem:
        sys.exit(f"error: {problem}")
    if chosen is None:
        recipe = recipe_for(model.architecture or "", model.model_id)
        found = multinode.options(model, vram, prices=prices, safety_margin=args.safety_margin,
                                  nodes=args.nodes, instance_type=args.instance_type)
        args.gpu_names, args.gpu_note = (), ""
        if not args.instance_type:
            found, args.gpu_note = drop_unsupported(recipe, found, lambda o: o.instance.gpu)
            args.gpu_names = documented_gpus(recipe)
        if not found:
            where = f" on {args.instance_type}" if args.instance_type else ""
            sys.exit(f"error: {args.model} does not fit across {args.nodes} nodes{where} "
                     f"(it needs ~{vram.total_gb:,.0f} GiB). Use more nodes or larger nodes.")
        cands = choice.candidates(model, recipe, [], None, found, args, prices)
        pins = choice.pins_hardware(recipe) and not args.instance_type
        chosen = choice.choose(cands, pins=pins)
        args.choice = (cands, chosen, pins)
    opt = chosen.group
    _launch_check(args, opt.instance, opt.nodes)
    if args.json:
        import json
        lay = multinode.deployed(opt, model, args)
        print(json.dumps({"model": args.model,
                          "request": {"weight_quant": args.quant, "kv_quant": args.kv_quant, "seq_len": args.seq,
                                      "deploy_problem": deploy_problem(model, args.quant, args.kv_quant)},
                          "serving": {"tier": "vllm", "kind": "MultiNodeEndpoint", "min_replicas": None},
                          "multinode": {
            "instance_type": opt.instance.name, "nodes": opt.nodes, "gpus": opt.total_gpus,
            "tp_degree": lay.tp, "pp_degree": lay.pp,
            "layout": multinode.label(lay),
            "max_num_seqs": lay.max_seqs,
            "efa_per_node": multinode.efa_interfaces(opt.instance), "price_usd_h": round(opt.price_usd_h, 4),
            "need_gib": round(vram.total_gb, 1), "per_node_gib": round(opt.per_node_gb, 1)},
                          "choice": choice_json(args),
                          "launch_check": quotas.as_json(args.quota)}, indent=2))
    else:
        multinode.print_recommendation(model, vram, opt, args, forced, prices, price_src)
    if args.deploy:
        from .gitops import deploy_model
        name, path, body, msg = multinode.build_yaml(model, vram, opt, args)
        return deploy_model(name, path, body, msg, args)
    return 0


def _kind_cpu(args) -> int:
    """Cores the serving kind's pod requests by default (cpu.KIND_DEFAULT_CPU):
    the llm-d tiers when asked for (or --min-replicas), else a VLLMEndpoint."""
    from .cpu import KIND_DEFAULT_CPU
    if args.tier == "llm-d-disagg":
        return KIND_DEFAULT_CPU["LLMDDisaggEndpoint"]
    if args.tier == "llm-d" or args.min_replicas is not None:
        return KIND_DEFAULT_CPU["LLMDEndpoint"]
    return KIND_DEFAULT_CPU["VLLMEndpoint"]


def _launch_check(args, inst, count: int) -> None:
    """Sets args.quota and args.quota_note: whether the account's EC2 vCPU
    quotas leave room for `count` nodes of `inst` (quotas.py)."""
    args.quota = quotas.check(inst, count, args.region, verbose=args.verbose)
    args.quota_note = quotas.warning(args.quota, inst, count, args.region)


def _apply_card(model, recipe, args) -> None:
    """The model card's serving command (card.py): a note, and with
    --use-card-flags (no recipe) its flags in extraArgs."""
    from . import card
    args.card = card.read(model.model_id, args.hf_token)
    use = getattr(args, "use_card_flags", False)
    s = args.card
    applied = bool(use and recipe is None and (s.flags or s.tool_parser or s.reasoning_parser))
    if applied:
        # The card's first: the operator's own --extra-arg wins (vLLM takes the last), and a flag the
        # operator gave is not repeated.
        from .recipes import _flag_groups, flag_names
        from .render import _expand_extra_args
        own = flag_names(_expand_extra_args(list(args.extra_arg or [])))
        taken = [t for g in _flag_groups(s.flags) if g[0] not in own for t in g]
        args.extra_arg = [json.dumps(taken), *(args.extra_arg or [])] if taken else args.extra_arg
        args.card_parsers = (s.tool_parser, s.reasoning_parser)
    elif use and recipe is not None:
        print("  note: --use-card-flags does nothing for a model with a recipe (the recipe's flags apply).",
              file=sys.stderr)
    args.card_note = card.note(args.card, recipe, applied=applied)


def _no_image_for_hybrid(model, image: str, args):
    """A Mistral 5 hybrid (NemoChonk) without an image named for it: sized, with
    a warning that no published vLLM image serves it; never deployed that way
    (it would restart on its GPU node forever)."""
    if model.architecture != mistral_params.HYBRID_ARCH or image:
        return model
    if args.deploy:
        sys.exit(f"error: cannot --deploy {model.model_id}: {mistral_params.NO_IMAGE}. Build an image from "
                 f"that fork and name it: --vllm-image IMAGE.")
    from dataclasses import replace
    return replace(model, warnings=[*model.warnings, f"new-model reads and sizes this model, but "
                                    f"{mistral_params.NO_IMAGE}. To deploy it, build an image from that fork "
                                    f"and pass --vllm-image IMAGE."])


def _cache_decision(model, vram, args) -> tuple[bool, str]:
    """(stream from the S3 cache?, a note for the user). Streams only a model
    whose complete copy is in the cluster's cache bucket."""
    bucket = cache.cache_bucket()
    if not bucket or args.no_stream:
        return False, ""
    state = cache.weights_cached(bucket, model.model_id)
    if state:
        return True, ""
    if state is None:
        return False, (f"could not check the model cache s3://{bucket} (AWS credentials?); "
                       f"the weights are downloaded.")
    if vram.weights_gb >= cache.STREAM_ADVICE_MIN_GIB:
        return False, (f"{vram.weights_gb:,.0f} GiB are downloaded on every start. To stream them from S3 "
                       f"instead: ./platformctl cache-model {model.model_id}, then run new-model again.")
    return False, ""


def _with_speculative(opts, recipe, args):
    """Every option's speed with the recipe's speculative decoding, when it is
    used: from the option's own step (throughput.with_speculative)."""
    if not getattr(args, "speculative_on", False):
        return opts
    from dataclasses import replace
    if speculative.self_drafting(recipe):
        return [replace(o, speculative=True) for o in opts]      # always on, not priced
    from .throughput import per_user_tok_s, with_speculative
    drafted, acc = speculative.drafted_tokens(recipe.speculative), speculative.accepted(recipe)
    passes = speculative.draft_passes(recipe.speculative)
    draft_bytes = getattr(args, "draft_gib", 0.0) * 2**30
    mode = getattr(args, "speculative", "auto")
    out = []
    for o in opts:
        if o.step is None:
            out.append(o)
            continue
        step = with_speculative(o.step, drafted, acc, draft_bytes=draft_bytes, passes=passes)
        speed = per_user_tok_s(o.single_stream_tok_s, max(1, args.users), step)
        # Decided on decoding, which is what the draft changes: other users'
        # prompts pause the answers as long with it as without, so they make
        # the gain look smaller but never turn it into a loss.
        decode = [per_user_tok_s(o.single_stream_tok_s, max(1, args.users), replace(s, prefill_s=0.0))
                  for s in (step, o.step)]
        if speculative.pays(mode, *decode):
            out.append(replace(o, step=step, per_user_tok_s_at_users=speed, speculative=True))
        else:
            out.append(o)
    return out


def _list_manifest_gpus(model, vram, pick, cands, args, scaling, prices):
    """Sets args.manifest_gpus (gpu_list.py) and returns the recommendation:
    the cheapest option the manifest runs on as written. Not with
    --instance-type (the pin decides), a fleet (each type needs its own
    replica count) or the disaggregated tier (per-pool layouts)."""
    args.manifest_gpus, args.manifest_gpu_vram_gb, args.manifest_max_node_gpus = (), None, 0
    if pick is None or args.instance_type or scaling is not None or pick.group is not None:
        return pick
    from . import gpu_list
    from .render import build_endpoint_yaml, pick_tier, resolve_kind
    kind = resolve_kind(pick_tier(args, pick.option, None), args, None)
    if kind == "LLMDDisaggEndpoint":
        return pick
    found = gpu_list.same_manifest(kind, model, vram, pick, cands, args, build_endpoint_yaml)
    args.manifest_gpus, args.manifest_gpu_vram_gb = found.names, found.min_vram_gb
    opt = found.cheapest.option
    # A shared (time-sliced) GPU runs on the gpu-shared pool; the llm-d
    # disaggregated tier is left out above; a group pins its type.
    shared = kind == "VLLMEndpoint" and opt.total_gpus == 1 and opt.shared_eligible
    if kind in ("VLLMEndpoint", "LLMDEndpoint") and not shared:
        args.manifest_max_node_gpus = gpu_list.largest_node(found.names, opt.total_gpus, args.max_price, prices)
    return found.cheapest


def _settle_speculative(best, recipe, args) -> None:
    """The chosen option decides: the manifest gets the flags only if it is
    served with them, and the note says why or why not."""
    if not getattr(args, "speculative_on", False):
        return
    args.speculative_on = bool(best is not None and best.speculative)
    args.speculative_note = speculative.note(getattr(args, "speculative", "auto"), args.users,
                                             args.speculative_on, recipe)


def _speculative_decision(recipe, vram, args):
    """Sets args.speculative_on and args.speculative_note; returns the GPU
    memory estimate with the draft's weights when it is used."""
    mode = getattr(args, "speculative", "auto")
    args.speculative_on = speculative.enabled(recipe, mode)
    args.draft_gib = 0.0
    args.speculative_note = speculative.note(mode, args.users, args.speculative_on, recipe) \
        if recipe is not None and recipe.speculative else ""
    if not args.speculative_on:
        return vram
    draft_gib = 0.0
    if speculative.draft_model(recipe.speculative):
        from .model import _checkpoint_bytes
        try:
            draft_gib = _checkpoint_bytes(speculative.draft_model(recipe.speculative), args.hf_token) / 2**30
        except Exception:   # unreachable or unknown: said, not guessed
            args.speculative_note += " The draft's size could not be read: it is not in the GPU memory."
            draft_gib = 0.0
    args.draft_gib = draft_gib
    return speculative.with_draft(vram, draft_gib)


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    # Kept for the preview's "Deploy it" line, which repeats the command as given.
    args.argv = list(sys.argv[1:] if argv is None else argv)
    if args.min_replicas is not None:
        if args.min_replicas < 0:
            p.error("--min-replicas must be 0 or more")
        if args.tier in ("vllm", "llm-d-disagg"):
            p.error(f"--min-replicas applies to the llm-d tier only (got --tier {args.tier})")
        # The two paths below never emit an llm-d manifest: refuse the flag
        # instead of dropping it without a word.
        if args.undeploy is not None:
            p.error("--min-replicas applies to deploying an llm-d model (not with --undeploy)")
        if args.source == "bedrock":
            p.error("--min-replicas applies to self-hosted llm-d models only "
                    "(not with --source bedrock)")

    # --undeploy is a pure file/git operation: short-circuit before any HF fetch
    # or pricing call (no model metadata needed to delete a manifest).
    if args.undeploy is not None:
        from .gitops import undeploy_model
        return undeploy_model(args.undeploy, args)
    if args.status is not None:
        from .gitops import status_model
        return status_model(args.status, args)

    # --source bedrock: enroll or list Amazon Bedrock models. Handled entirely by
    # the bedrock module; short-circuit BEFORE any HF fetch / VRAM sizing /
    # instance recommendation, none of which apply to a managed Bedrock model.
    if args.source == "bedrock":
        from .bedrock import run_bedrock
        return run_bedrock(args)

    # Every other path needs a model to size/recommend.
    if not args.model:
        p.error("the 'model' argument is required (unless using --undeploy or --status)")
    if not is_valid_hf_model_id(args.model):
        sys.exit(f"error: {args.model!r} is not a Hugging Face model id (expected org/name, e.g. "
                 f"Qwen/Qwen2.5-7B-Instruct).")
    if args.batch is not None and args.batch < 1:
        sys.exit("error: --batch must be >= 1")
    if args.limit is not None and args.limit < 1:
        sys.exit("error: --limit must be >= 1")
    managed = _managed_extra_arg(args.extra_arg)
    if managed:
        sys.exit(f"error: --extra-arg {managed[0]} sets what the manifest already sets: {managed[1]}.")
    if args.instance_type and is_valid_instance_type(args.instance_type) and \
            not any(i.name == args.instance_type for i in INSTANCES):
        sys.exit(f"error: --instance-type {args.instance_type} is not a GPU instance in the catalog, so the "
                 f"model cannot be sized against it. Pick a supported GPU type, or drop --instance-type.")

    if not 0.0 <= args.safety_margin < 0.5:
        sys.exit("error: --safety-margin must be in [0.0, 0.5)")
    # No ceiling unless --max-price sets one: the table lists every type the
    # model fits on and the cheapest is the pick; a ceiling only flags.
    if args.max_price is not None and args.max_price <= 0:
        sys.exit("error: --max-price must be > 0")
    args.max_price = args.max_price if args.max_price is not None else math.inf
    if not 0.1 <= args.utilization <= 1.0:
        sys.exit("error: --utilization must be in [0.1, 1.0]")
    if args.target_tok_s is not None and args.target_tok_s < 0:
        sys.exit("error: --target-tok-s must be >= 0")
    if args.instance_type is not None and not is_valid_instance_type(args.instance_type):
        sys.exit(f"error: --instance-type {args.instance_type!r} is not a valid EC2 instance "
                 f"type (expected e.g. g6.2xlarge).")
    if args.avg_context is not None and args.avg_context < 1:
        sys.exit("error: --avg-context must be >= 1")

    # Internal fleet-mode flag — set programmatically, not by CLI.
    args.target_users = None

    if args.users is not None and args.users < 1:
        sys.exit("error: --users must be >= 1")

    # Apply workload preset: it fills only what was not given (None = not given).
    args._preset_applied: list[str] = []
    args.input_tokens, args.output_tokens = DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS
    target_given = args.target_tok_s is not None
    if args.workload:
        preset = WORKLOAD_PRESETS[args.workload]
        args.input_tokens, args.output_tokens = preset["input_tokens"], preset["output_tokens"]
        if args.avg_context is None:
            args.avg_context = preset["avg_context"]
            args._preset_applied.append(f"--avg-context {preset['avg_context']}")
        if args.target_tok_s is None:
            args.target_tok_s = float(preset["target_tok_s"])
            target_given = True
            args._preset_applied.append(f"--target-tok-s {preset['target_tok_s']}")
        if args.users is None:
            args.users = preset["users"]
            args._preset_applied.append(f"--users {preset['users']}")
    # Whether the load was said (for the tip on how to size for one).
    args.sizing_given = (args.users is not None, target_given)
    args.users = args.users if args.users is not None else 1
    args.target_tok_s = args.target_tok_s if args.target_tok_s is not None else DEFAULT_TARGET_TOK_S
    # Without a target, plan for a usable speed (an explicit --target-tok-s 0 opts out).
    args.speed_floor = args.target_tok_s if target_given else MIN_USABLE_TOK_S

    args.region = detect_region(args.region)
    prices, price_src = resolve_prices(args.region, args.refresh_prices, args.verbose)
    # Only what the region offers is recommended (None: unknown, nothing left out).
    offered = resolve_offerings(args.region, args.refresh_prices, args.verbose)
    set_region_offerings(offered)
    # The region list covers catalog types only: a type outside the catalog is
    # reported as such below, not as missing from the region.
    in_catalog = any(i.name == args.instance_type for i in INSTANCES)
    if args.instance_type and in_catalog and offered is not None and args.instance_type not in offered:
        sys.exit(f"error: --instance-type {args.instance_type} is not offered in {args.region} "
                 f"(EC2 DescribeInstanceTypeOfferings). Pick a type the region offers, or another region "
                 f"(--region, or the environment's region in its tfvars).")

    # Always size VRAM for 1 user (minimal fit check). The user count is
    # handled by fleet scaling, not by inflating the per-instance VRAM estimate.
    if args.vllm_image is not None and not is_valid_image_ref(args.vllm_image):
        sys.exit(f"error: --vllm-image {args.vllm_image!r} is not a valid container image reference "
                 f"(expected e.g. vllm/vllm-openai:v0.40.0 or registry.example.com/org/vllm@sha256:...).")
    model = fetch_model(args.model, args.hf_token)
    if model.recipe_base:
        from . import vllm_recipes
        vllm_recipes.register_base(model.model_id, model.recipe_base)
    args.seq, args.max_model_len, too_long = context.resolve(args.seq, model.max_position, model.rope_scaled)
    if too_long:
        sys.exit(f"error: {too_long}")
    if args.avg_context is not None and args.avg_context > model.max_position:
        sys.exit(f"error: --avg-context {args.avg_context:,} is longer than the model's context window "
                 f"({model.max_position:,} tokens).")
    from . import tasks
    task = getattr(model, "pipeline_tag", "")
    not_served = tasks.refusal(model.model_id, task, model.architecture or "")
    if not_served:
        sys.exit(not_served)
    check_task = tasks.warning(model.model_id, task, model.architecture or "")
    if check_task:
        model = dataclasses.replace(model, warnings=[*model.warnings, check_task])
    not_generative = _encoder_model(model.architecture or "")
    if not_generative:
        sys.exit(f"error: {model.model_id} is {not_generative} ({model.architecture}). new-model sizes and "
                 f"deploys generative models, served on the chat and completions API; an embedding or "
                 f"classification model is not one.")
    if args.tp and model.num_heads % args.tp:
        fits = [t for t in (1, 2, 4, 8) if model.num_heads % t == 0]
        sys.exit(f"error: --tp {args.tp} does not divide the model's {model.num_heads} attention heads "
                 f"(tensor parallelism splits them evenly): use --tp {' or '.join(map(str, fits))}, or omit it.")
    # A model newer than the platform's vLLM release would crash-loop on its GPU
    # node: stop before anything is written, unless an image is chosen for it.
    recipe = recipe_for(model.architecture or "", model.model_id)
    if recipe is not None and args.vllm_image:
        # The recipe's options are the ones the operator's image accepts.
        from . import vllm_recipes
        recipe = vllm_recipes.for_image(model.model_id, args.vllm_image)
    _apply_card(model, recipe, args)
    image = args.vllm_image or (recipe.image if recipe else "")
    model = _no_image_for_hybrid(model, image, args)
    unsupported = unsupported_reason(model, image) if model.architecture != mistral_params.HYBRID_ARCH else ""
    if unsupported:
        sys.exit(explain(model.model_id, unsupported, args.card.image))
    try:
        args.quant = resolve_weight_quant(model, args.quant)
    except ValueError as e:
        sys.exit(f"error: {e}")
    # A manifest that vLLM would not serve as sized is never committed.
    problem = deploy_problem(model, args.quant, args.kv_quant)
    if args.deploy and problem:
        sys.exit(f"error: cannot --deploy: {problem}")
    vram  = estimate_vram(model, args.quant, args.kv_quant, args.seq,
                          args.batch, 1,
                          avg_context_len=args.avg_context)
    vram = _speculative_decision(recipe, vram, args)
    args.stream_from_cache, args.cache_note = _cache_decision(model, vram, args)
    from .render import cold_start_seconds
    args.expected_start_s = cold_start_seconds(vram.weights_gb, bool(args.stream_from_cache))
    args.quota, args.quota_note = None, ""
    if args.nodes is not None:
        return _serve_multinode(model, vram, args, prices, forced=True, price_src=price_src)
    opts  = find_options(
        total_need_gb=vram.total_gb,
        num_heads=model.num_heads,
        tp_pin=args.tp,
        require_in_cluster=args.in_cluster_only,
        safety_margin=args.safety_margin,
        prices=prices,
        max_price=args.max_price,
        model=model,
        weight_q=args.quant,
        kv_q=args.kv_quant,
        users=args.users,                 # per-user speed (and the TP choice) at the real load
        context=args.avg_context or min(1024, args.seq),
        input_tokens=args.input_tokens,
        output_tokens=args.output_tokens,
        vram=vram,
        pod_cpu=_kind_cpu(args),
    )
    # A disaggregated tier is only as good as its PD rendering: do not pick a
    # cheaper GPU type for which the site has no pd_cluster recipe and then
    # silently serve the aggregated flags to both pools. Only an explicit
    # --tier llm-d-disagg asks for it; auto stays on VLLMEndpoint.
    from .render import restrict_to_disaggregated
    wants_pd = getattr(args, "tier", "auto") == "llm-d-disagg"
    args.gpu_names, args.gpu_note = (), ""
    if not args.instance_type:
        if wants_pd:
            opts, pd_note = restrict_to_disaggregated(model, recipe, opts, tp_pin=args.tp)
            if pd_note:
                args.gpu_note = pd_note
        opts, unsupported_note = drop_unsupported(recipe, opts, lambda o: o.instance.gpu)
        args.gpu_note = " ".join(x for x in (args.gpu_note, unsupported_note) if x)
        args.gpu_names = documented_gpus(recipe)
    # The throughput of the layout the manifest will carry, not of plain TP,
    # and the sequences each engine runs at once (--max-num-seqs).
    from .render import _expand_extra_args
    opts = apply_deployed_layouts(opts, recipe, model, args.quant, args.kv_quant, args.users, args.tp,
                                  user_args=tuple(_expand_extra_args(list(args.extra_arg or []))), vram=vram,
                                  kind=("LLMDDisaggEndpoint"
                                        if getattr(args, "tier", "auto") == "llm-d-disagg" else None))
    opts = _with_speculative(opts, recipe, args)

    # --instance-type: pin the exact type. Resolve it against the *fitting* set
    # (find_options already dropped every instance the model can't fit — per-GPU
    # VRAM, attention-head divisibility, or host RAM). If no node of it holds
    # the model, a group of it may; else ABORT with a clear reason instead of
    # emitting a manifest that would OOM (CrashLoopBackOff) or hang Pending. If
    # it fits, size the manifest to the PINNED type (its gpuCount/TP), not the
    # auto-picked best — so gpuCount can't drift from the pinned hardware.
    pinned = None
    if args.instance_type:
        inst = next((i for i in INSTANCES if i.name == args.instance_type), None)
        if inst is None:
            sys.exit(
                f"error: --instance-type {args.instance_type} is not a GPU instance in the "
                f"catalog, so the model cannot be sized against it. Pick a supported GPU "
                f"type, or drop --instance-type to let the recommender choose.")
        # A type the gpu-inference NodePool refuses can never be launched by
        # Karpenter: the pinned pod would stay Pending forever.
        refusal = nodepool_refusal(inst, "gpu-inference")
        if refusal is not None:
            sys.exit(
                f"error: --instance-type {args.instance_type} cannot be launched by this "
                f"cluster: the gpu-inference NodePool requires {refusal} "
                f"(terraform/30.eks/30.cluster/karpenter/gpu-inference.yaml), so the pod "
                f"would stay Pending. Pick a type the NodePool allows, or drop "
                f"--instance-type to let the recommender choose.")
        pinned = next((o for o in opts if o.instance.name == args.instance_type), None)
        host_need = host_memory_required_gib(model, args.quant)
        if pinned is None and inst.mem_gb < host_need and vram.total_gb <= inst.total_vram_gb:
            sys.exit(
                f"error: {args.model} fits {args.instance_type}'s GPU memory ({inst.total_vram_gb} GiB) but not its "
                f"host memory: the model's pod needs ~{host_need} GiB (vLLM stages the weights through host "
                f"memory while loading) and {args.instance_type} has {inst.mem_gb} GiB. Use a larger size of the "
                f"same family, or drop --instance-type.")
        if pinned is None:
            if multinode.check_request(args) is None and multinode.options(
                    model, vram, prices=prices, safety_margin=args.safety_margin, instance_type=args.instance_type):
                return _serve_multinode(model, vram, args, prices, forced=False, price_src=price_src)
            sys.exit(_no_fit_on_pinned(args, inst, vram, opts, model, prices))

    # Every way to serve it here, and the pick (choice.py): one node of each
    # type (with --users, the replicas each needs), and groups of nodes
    # whenever a MultiNodeEndpoint can serve the request. With
    # --instance-type the fleet is sized on the pinned type only: the
    # manifest pins that type, so its replica count must be the pinned
    # type's, not the cheapest fleet's on some other hardware.
    fleets = None
    if opts and args.users > 1:
        fleets = compute_scaling(
            opts=[pinned] if pinned is not None else opts,
            vram=vram,
            target_users=args.users,
            utilization_factor=args.utilization,
            safety_margin=args.safety_margin,
            target_tok_s=args.speed_floor,
        ) or None
    groups = []
    if not args.instance_type:
        groups, _ = drop_unsupported(recipe, multinode.options(model, vram, prices=prices,
                                                               safety_margin=args.safety_margin),
                                     lambda g: g.instance.gpu)
        problem = multinode.check_request(args)
        if problem and groups and not opts:
            sys.exit(f"error: {problem}")      # only a group holds it, and the flags rule one out
        if problem:
            groups = []
    cands = choice.candidates(model, recipe, opts, fleets, groups, args, prices)
    pins = choice.pins_hardware(recipe) and not args.instance_type
    pick = (next((c for c in cands if c.option is pinned), None) if pinned is not None
            else choice.choose(cands, pins=pins))
    args.choice = (cands, pick, pins)
    if pick is not None and pick.group is not None:
        return _serve_multinode(model, vram, args, prices, forced=False, price_src=price_src, chosen=pick)
    best = pick.option if pick is not None else None
    _settle_speculative(best, recipe, args)
    # With --users the pick is a fleet, of one replica or more (scaling[0] is the pick).
    scaling: list[ScalingRecommendation] | None = None
    if pick is not None and pick.fleet is not None:
        args.target_users = args.users
        scaling = [pick.fleet] + [s for s in fleets if s is not pick.fleet]
    pick = _list_manifest_gpus(model, vram, pick, cands, args, scaling, prices)
    if pick is not None:
        args.choice = (cands, pick, pins)
        best = pick.option

    # A target no option reaches: say so, and what the fastest one gives.
    if best is not None and args.target_tok_s > 0 and best.per_user_tok_s_at_users < args.target_tok_s \
            and (scaling is None or scaling[0].slo_unmet):
        fastest = max(opts, key=lambda o: o.per_user_tok_s_at_users)
        sys.stderr.write(
            f"warning: no option reaches {args.target_tok_s:,.0f} tok/s per user; the fastest here, "
            f"{fastest.instance.name}, gives ~{fastest.per_user_tok_s_at_users:,.0f} tok/s. Lower "
            f"--target-tok-s, or use a smaller model or a quantized checkpoint (fewer bytes per token).\n")

    # The llm-d tiers run a model on one node with tensor parallelism only. If
    # the layout that goes into the manifest needs pipeline parallelism, an llm-d
    # manifest cannot work: stop here instead of emitting it. (--tier auto keeps
    # such a layout on vLLM by itself, unless --min-replicas forces llm-d.)
    if best is not None:
        from .render import pick_tier
        chosen = scaling[0].option if scaling else best
        tier = pick_tier(args, best, scaling)
        if tier != "vllm" and chosen.pp_degree > 1:
            asked = "--min-replicas needs" if args.tier == "auto" else f"--tier {args.tier} is"
            sys.exit(
                f"error: {asked} the llm-d tier, which cannot run pipeline "
                f"parallelism, but {args.model} on {chosen.instance.name} needs it "
                f"({chosen.parallelism_label}). Deploy on the vllm tier (--tier vllm, "
                f"without --min-replicas), or make the model fit a tensor-parallel "
                f"layout (--tp N, or a smaller --quant such as int4).")

    if best is not None:
        from .render import pick_tier, resolve_kind
        from .render_summary import replicas_of
        chosen = scaling[0].option if scaling else best
        kind = resolve_kind(pick_tier(args, best, scaling), args, scaling)
        _launch_check(args, chosen.instance, replicas_of(kind, args, scaling)[1])

    # Disaggregation needs the recipe's pd_cluster rendering; do not let a
    # no-recipe model fall back to the common flags in two pools.
    if getattr(args, "tier", "auto") == "llm-d-disagg" and best is not None:
        from .render import require_disaggregated
        require_disaggregated(model, recipe, best, args)

    if args.json:
        print_json(model, vram, opts, best, args, price_src, scaling)
    else:
        print_human(model, vram, opts, best, args, price_src, scaling, prices)

    # --deploy: write the recommended manifest + commit + push. Requires a real
    # recommendation — refuse if nothing fits within the constraints.
    if args.deploy:
        if best is None:
            sys.stderr.write("\ncannot --deploy: no instance fits the model within "
                             "the given constraints (adjust the flags"
                             + (", e.g. raise --max-price" if not math.isinf(args.max_price) else "") + ").\n")
            return 2
        from .gitops import deploy_model
        from .render import build_endpoint_yaml, pick_tier, resolve_kind
        kind = resolve_kind(pick_tier(args, best, scaling), args, scaling)
        name, yaml_path, yaml_body, commit_msg = build_endpoint_yaml(
            kind, model, vram, best, args, scaling)
        return deploy_model(name, yaml_path, yaml_body, commit_msg, args)

    return 0 if best else 2
