"""A model's recipe from recipes.vllm.ai: the only source of recipes.

recipes.vllm.ai publishes every recipe it renders as JSON at
https://recipes.vllm.ai/<org>/<repo>.json (format: the site's SCHEMA.md and
https://recipes.vllm.ai/recipe.schema.json). From it new-model takes what the
model's guide states and the platform can apply:

- the image (`model.docker_image`, the NVIDIA one) when vLLM releases do not
  serve the model yet;
- the tool-call and reasoning parsers (`features.tool_calling`, `.reasoning`);
- the flags and environment always needed (`model.base_args`, `.base_env`, the
  Rust front end when it is the recipe's default);
- per EC2 GPU type: a single-node layout from its default `presets` entry for
  this checkpoint's variant (TP x DP, its flags and environment; opt-in
  presets are benchmark lanes) and the flags of `hardware_overrides` (by GPU,
  else by GPU generation);
- the GPU types the recipe marks unsupported.

- speculative decoding (a draft model), kept apart: new-model uses it only
  where it pays, and counts the draft in the GPU memory (speculative.py). A
  speculative config it cannot use (a placeholder path) is left out with a
  note; the rest of the recipe still applies.

Left out, with a note: opt-in features, multi-node presets, the flags the
platform sets itself (model length, parallelism, parsers, ports), and the
environment of other accelerator stacks (Ascend, ROCm).

The site is read once per model and new-model run, with a short timeout. A
model without a recipe there, or a site that cannot be reached, simply has no
recipe: new-model goes on as before and says so.

The site is external data. Every value that reaches the manifest is checked
here (an image reference, parser names, flag names, environment names, no
control characters); a recipe with anything else is not used at all. A
recipe's image replaces the platform's tested image only when the platform's
vLLM release cannot load the model (vllm_support).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import replace
from types import MappingProxyType

from .catalog import INSTANCES
from .model import _SSL_CONTEXT   # the CA bundle that works for Hugging Face here
from . import speculative
from .paths import is_valid_image_ref
from .recipes import (CUDA_COMPAT_LD_LIBRARY_PATH, EXPERT_PARALLEL_FLAG, Disaggregated, Layout, MultiNodeRecipe,
                      Recipe, _flag_groups, _HF_MODEL_ID, gpu_name)

SITE = "https://recipes.vllm.ai"
TIMEOUT_S = 10
MAX_BYTES = 4 * 1024 * 1024

# recipes.vllm.ai hardware ids of GPUs that EC2 offers -> catalog GPU labels.
HARDWARE_GPU = MappingProxyType({
    "h100": "H100 80GB", "h200": "H200 141GB", "b200": "B200 180GB", "b300": "B300 288GB",
    "l40s": "L40S", "rtx_pro_6000": "RTX PRO 6000",
})
# The reverse, for the site's per-hardware renderings.
CATALOG_HARDWARE = MappingProxyType({gpu: hw for hw, gpu in HARDWARE_GPU.items()})
# A catalog GPU label -> its generation, the recipe format's generation keys
# (hopper, blackwell, ada, ampere): the catalog's arch_family.
GPU_GENERATION = MappingProxyType({i.gpu: (i.arch_family or "").lower() for i in INSTANCES})

# Flags the platform sets from its own fields: a recipe's value would clash.
PLATFORM_FLAGS = frozenset({
    "--max-model-len", "--tensor-parallel-size", "-tp", "--pipeline-parallel-size", "-pp",
    "--data-parallel-size", "-dp", "--enable-expert-parallel", "--gpu-memory-utilization",
    "--tool-call-parser", "--enable-auto-tool-choice", "--reasoning-parser",
    "--served-model-name", "--host", "--port", "--model", "--download-dir", "--load-format",
    "--model-loader-extra-config",
})
# The data-parallel deployment flags (one API server per rank behind a router):
# the platform runs one endpoint that balances its ranks itself.
_DP_DEPLOYMENT_PREFIX = "--data-parallel-"
_EXPERT_PARALLEL_STRATEGIES = ("_tep", "_dep")
_SPECULATIVE = "--speculative-config"
# vLLM's short forms, written out so the platform's flags are recognised.
_SHORT_FLAGS = MappingProxyType({"-tp": "--tensor-parallel-size", "-dp": "--data-parallel-size",
                                 "-pp": "--pipeline-parallel-size"})
_FLAG_NAME = re.compile(r"\A--[a-z0-9][a-z0-9_.-]*\Z")
_PARSER_NAME = re.compile(r"\A[A-Za-z0-9_.-]+\Z")
_ENV_NAME = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
# A recipe is written into the manifest new-model deploys. It may tune vLLM; it
# may not choose what code the model pod runs. Its image comes from the vLLM
# project's repositories on Docker Hub (`vllm/...`), and it sets none of the
# variables that make the dynamic loader, Python or a shell load other code, nor
# a plugin list. tests/test_recipe_trust.py
TRUSTED_RECIPE_IMAGE = re.compile(r"\A(?:docker\.io/)?vllm/[a-z0-9][a-z0-9._-]*[:@]")
_CODE_LOADING_ENV = frozenset({"LD_PRELOAD", "LD_AUDIT", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME",
                               "PYTHONUSERBASE", "PYTHONINSPECT", "BASH_ENV", "ENV", "PERL5OPT", "NODE_OPTIONS"})


class UntrustedRecipe(ValueError):
    """A recipe that would choose the code its model pod runs."""


def trusted_recipe_image(ref: str) -> bool:
    return TRUSTED_RECIPE_IMAGE.match(ref) is not None


_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# Environment of other accelerator stacks (Huawei Ascend / HCCL, AMD ROCm).
_OTHER_ACCELERATOR_ENV = ("HCCL_", "ASCEND_", "VLLM_ASCEND_", "PYTORCH_NPU_", "TASK_QUEUE_ENABLE",
                          "VLLM_ROCM_", "ROCM_", "HIP_", "HSA_")


class RecipeUnavailable(Exception):
    """recipes.vllm.ai could not be read (network, timeout, a bad response)."""


_CACHE: dict[str, tuple[Recipe | None, str]] = {}
_UNCHECKED: dict[str, Recipe] = {}          # before image_check: for --vllm-image
_DISAGG_CACHE: dict[tuple[str, str], tuple[Disaggregated | None, str]] = {}
_MULTI_CACHE: dict[tuple[str, str, str], tuple[MultiNodeRecipe | None, str]] = {}


# A model without a recipe of its own -> the base model whose recipe it uses
# (model.recipe_base: the card's base_model, same architecture and shape).
_BASES: dict[str, str] = {}
# Not inherited: the fine-tune's own repo is the code --trust-remote-code would
# run (not the base model's), and a draft's acceptance was measured on the base.
# --quantization: vLLM reads it from the checkpoint, and a quantized fine-tune's is not its base model's.
_NOT_INHERITED = frozenset({"--trust-remote-code", _SPECULATIVE, "--quantization", "-q"})


def register_base(model_id: str, base_id: str) -> None:
    """Use `base_id`'s recipe for `model_id` when the site has none for it."""
    if base_id and base_id != model_id:
        _BASES[model_id] = base_id


def page_of(model_id: str) -> str:
    """The model whose recipe `model_id` is served with: itself, or after
    _read found none of its own, its base model."""
    return _INHERITED.get(model_id, model_id)


_INHERITED: dict[str, str] = {}


def clear_cache() -> None:
    _BASES.clear()
    _INHERITED.clear()
    _CACHE.clear()
    _UNCHECKED.clear()
    _DISAGG_CACHE.clear()
    _MULTI_CACHE.clear()
    _HW_CACHE.clear()


def _fetch(url: str) -> dict | None:
    """The JSON at `url`; None when the site has no such recipe (404)."""
    req = urllib.request.Request(url, headers={"User-Agent": "ai-platform-new-model", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S, context=_SSL_CONTEXT) as resp:
            body = resp.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise RecipeUnavailable(f"HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RecipeUnavailable(str(getattr(e, "reason", e))) from e
    if len(body) > MAX_BYTES:
        raise RecipeUnavailable("response too large")
    try:
        doc = json.loads(body)
    except ValueError:
        return None          # an HTML page: the site serves no recipe under that path
    return doc if isinstance(doc, dict) else None


def lookup(model_id: str, architecture: str = "") -> Recipe | None:
    """The model's recipe on recipes.vllm.ai, read once per model."""
    if model_id not in _CACHE:
        _CACHE[model_id] = _read(model_id, architecture)
    return _CACHE[model_id][0]


def lookup_note(model_id: str) -> str:
    """Why lookup() found no recipe, when that is worth saying ("" otherwise)."""
    return _CACHE.get(model_id, (None, ""))[1]


def _read(model_id: str, architecture: str) -> tuple[Recipe | None, str]:
    try:
        doc = _fetch(f"{SITE}/{model_id}.json")
        if doc is None and model_id in _BASES:
            doc = _fetch(f"{SITE}/{_BASES[model_id]}.json")
            if doc is not None:
                _INHERITED[model_id] = _BASES[model_id]
    except RecipeUnavailable as e:
        return None, f"could not reach recipes.vllm.ai ({e}): no recipe applied"
    if doc is None:
        return None, ""
    page = page_of(model_id)
    try:
        recipe = from_json(doc, page, architecture, _renderings(doc, page))
        if page != model_id:
            recipe = _inherited(recipe, model_id, page)
    except UntrustedRecipe as e:
        return None, f"the recipe for {model_id} on recipes.vllm.ai is not used: {e}. no recipe applied"
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        return None, f"could not read the recipe for {model_id} on recipes.vllm.ai ({e}): no recipe applied"
    base = _image_only_if_needed(recipe, architecture)
    _UNCHECKED[model_id] = base
    from . import image_check
    return image_check.checked(base), ""


def _without_inherited(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(t for g in _flag_groups(tokens) if g[0].partition("=")[0] not in _NOT_INHERITED for t in g)


def _inherited(recipe: Recipe, model_id: str, base: str) -> Recipe:
    """`base`'s recipe as `model_id` uses it: without _NOT_INHERITED, and saying so."""
    dropped = sorted({g[0] for toks in (recipe.extra_args, *(lay.extra_args for lay in recipe.layouts.values()),
                                         *recipe.gpu_args.values())
                      for g in _flag_groups(toks) if g[0].partition("=")[0] == "--trust-remote-code"})
    note = (f"{model_id} has no recipe of its own: {base}'s recipe is used (its model card's base_model, the "
            f"same architecture and shape). Check that it fits.")
    if dropped:
        note += (f" {base}'s recipe runs it with --trust-remote-code; the code would be {model_id}'s own: "
                 f"add --extra-arg --trust-remote-code after reading it.")
    return replace(recipe,
                   source=f"{SITE}/{base} (base model of {model_id})",
                   extra_args=_without_inherited(recipe.extra_args),
                   layouts={g: replace(lay, extra_args=_without_inherited(lay.extra_args))
                            for g, lay in recipe.layouts.items()},
                   gpu_args={g: _without_inherited(a) for g, a in recipe.gpu_args.items()},
                   speculative=(),
                   warnings=(*recipe.warnings, note))


def for_image(model_id: str, image: str) -> Recipe | None:
    """The model's recipe checked against `image` instead of the recipe's own
    (--vllm-image): its options are the ones that image accepts."""
    base = _UNCHECKED.get(model_id)
    if base is None or not image:
        return lookup(model_id)
    from . import image_check
    recipe = image_check.checked(replace(base, image=image))
    _CACHE[model_id] = (recipe, _CACHE.get(model_id, (None, ""))[1])
    return recipe


def _image_only_if_needed(recipe: Recipe, architecture: str) -> Recipe:
    """The recipe's image only for a model the platform's vLLM release cannot
    load: a model it serves keeps the platform's tested image."""
    if not recipe.image:
        return recipe
    from . import vllm_support
    tag = vllm_support.platform_vllm_tag()
    served = vllm_support.supported_architectures(tag) if tag else None
    notes = list(recipe.notes)
    if served is not None and architecture in served:
        env = tuple((k, v) for k, v in recipe.extra_env
                    if not (k == "LD_LIBRARY_PATH" and v == CUDA_COMPAT_LD_LIBRARY_PATH))
        notes.append(f"The recipe's image {recipe.image} is not needed: vLLM {tag} serves {architecture}, "
                     "so the platform's image is used.")
        return replace(recipe, image="", extra_env=env, notes=tuple(notes))
    if served is None:
        notes.append(f"The recipe's image {recipe.image} is used: whether vLLM {tag or '(unknown)'} serves "
                     f"{architecture} could not be checked.")
    return replace(recipe, notes=tuple(notes))


# --------------------------------------------------------------------------- #

def _strs(value, what: str) -> tuple[str, ...]:
    """Raw vLLM arguments, checked and normalised: `--a=1` -> `--a 1`, `-tp` ->
    `--tensor-parallel-size`."""
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{what} is not a list of strings")
    out: list[str] = []
    for tok in value:
        if _CONTROL.search(tok):
            raise ValueError(f"{what}: a control character in {tok!r}")
        if tok.startswith("--") and "=" in tok:
            name, val = tok.split("=", 1)
            out += [name, val]
        else:
            out.append(_SHORT_FLAGS.get(tok, tok))
    for g in _flag_groups(tuple(out)):
        if g[0].startswith("-") and not _FLAG_NAME.match(g[0]):
            raise ValueError(f"{what}: not a vLLM flag name: {g[0]!r}")
    return tuple(out)


def _env(value, what: str) -> dict[str, str]:
    """A recipe's environment, checked, without the variables of other
    accelerator stacks (Ascend, ROCm): some recipes put them in base_env, and
    on EC2's NVIDIA GPUs they do nothing but clutter the manifest."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{what} is not a mapping")
    env = {}
    for k, v in value.items():
        if not isinstance(k, str) or not _ENV_NAME.match(k):
            raise ValueError(f"{what}: not an environment variable name: {k!r}")
        if not isinstance(v, (str, int, float, bool)) or _CONTROL.search(str(v)):
            raise ValueError(f"{what}.{k}: not a plain value")
        if k in _CODE_LOADING_ENV or k.endswith("_PLUGINS"):
            raise UntrustedRecipe(f"it sets {k}, which loads other code into the model's processes")
        if not k.startswith(_OTHER_ACCELERATOR_ENV):
            env[k] = str(v)
    return env


def _parser(name: str, what: str) -> str:
    if name and not _PARSER_NAME.match(name):
        raise ValueError(f"{what}: not a parser name: {name!r}")
    return name


def _keep(args: tuple[str, ...], extra_flags: frozenset[str] = frozenset()) -> tuple[str, ...]:
    """Raw flags without the ones the platform sets itself (plus `extra_flags`
    for the multi-node launcher's own rendezvous/parallelism flags)."""
    skip = PLATFORM_FLAGS | extra_flags
    return tuple(t for g in _flag_groups(args)
                 if g[0] not in skip and not g[0].startswith(_DP_DEPLOYMENT_PREFIX) for t in g)


def _json_args(value) -> tuple[str, ...]:
    if not value:
        return ()
    if not isinstance(value, dict):
        raise ValueError("json_args is not a mapping")
    flags = tuple(str(f) for f in value)
    _strs(list(flags), "json_args")                      # flag names only
    return tuple(t for flag, obj in value.items() for t in (str(flag), json.dumps(obj, separators=(",", ":"))))


def _flag_value(args: tuple[str, ...], *flags: str) -> str:
    for g in _flag_groups(args):
        if g[0] in flags and len(g) > 1:
            return g[1]
    return ""


def _image(model: dict) -> str:
    img = model.get("docker_image")
    ref = img if isinstance(img, str) else str(img.get("nvidia") or "") if isinstance(img, dict) else ""
    if ref and not is_valid_image_ref(ref):
        raise ValueError(f"docker_image is not a valid image reference: {ref!r}")
    if ref and not trusted_recipe_image(ref):
        raise UntrustedRecipe(f"its image {ref} is not one of the vLLM project's (vllm/... on Docker Hub); "
                              "pass --vllm-image to choose an image yourself")
    return ref


def _feature_args(feat) -> object:
    """A feature's arguments: its own, or its default mode's (ZAYA1.5's
    spec_decoding has modes, default single_forward, and no args of its own)."""
    feat = feat if isinstance(feat, dict) else {}
    if "args" in feat or not isinstance(feat.get("modes"), dict):
        return feat.get("args")
    mode = feat["modes"].get(feat.get("default_mode"))
    return mode.get("args") if isinstance(mode, dict) else None


def _features(doc: dict) -> tuple[str, str, tuple[str, ...], list[str], tuple[str, ...]]:
    """(tool-call parser, reasoning parser, other default-on flags, notes,
    speculative decoding flags).

    Speculative decoding is kept apart, opt-in or not: new-model uses it only
    where it pays (speculative.py). A speculative config the platform cannot
    use (a placeholder path, no method or draft) is left out with a note: it
    must not cost the model the rest of its recipe."""
    features = doc.get("features") or {}
    opt_in = set(doc.get("opt_in_features") or ())
    tool = reasoning = ""
    extra: tuple[str, ...] = ()
    spec: tuple[str, ...] = ()
    notes: list[str] = []
    for name, feat in features.items():
        args = _strs(_feature_args(feat), f"features.{name}.args")
        if _SPECULATIVE in args:
            try:
                spec = speculative.checked(args)
            except ValueError as e:
                notes.append(f"The recipe's speculative decoding is not used ({e}).")
        elif name == "tool_calling":
            tool = _parser(_flag_value(args, "--tool-call-parser"), "tool-call parser")
            extra += _keep(args)
        elif name == "reasoning":
            reasoning = _parser(_flag_value(args, "--reasoning-parser"), "reasoning parser")
            extra += _keep(args)
        elif name not in opt_in:
            extra += _keep(args)
    return tool, reasoning, extra, notes, spec


def _variant(doc: dict, model_id: str, page_id: str) -> tuple[str, dict]:
    """(key, entry) of the recipe variant that is this checkpoint ("default", {} if none)."""
    for key, v in (doc.get("variants") or {}).items():
        if isinstance(v, dict) and (v.get("model_id") or page_id) == model_id:
            return str(key), v
    return "default", {}


def _layouts(doc: dict, variant: str = "default") -> dict[str, Layout]:
    """One single-node layout per EC2 GPU type: its default preset for this
    checkpoint's variant. Other presets are benchmark lanes the recipe does
    not serve with by default (the site's SCHEMA.md, `presets`)."""
    chosen: dict[str, dict] = {}
    for preset in (doc.get("presets") or {}).values():
        if not isinstance(preset, dict) or not preset.get("default"):
            continue
        gpu = HARDWARE_GPU.get(str(preset.get("hardware", "")))
        strategy = str(preset.get("strategy", ""))
        variants = preset.get("variants")
        if gpu is None or strategy == "pd_cluster" or strategy.startswith("multi_node") \
                or (isinstance(variants, list) and variant not in variants):
            continue
        chosen.setdefault(gpu, preset)
    layouts = {}
    for gpu, preset in chosen.items():
        args = _strs(preset.get("args"), "preset args")
        tp = _positive(preset.get("tp")) or _positive(_flag_value(args, "--tensor-parallel-size"))
        if not tp:
            continue
        dp = _positive(_flag_value(args, "--data-parallel-size")) or 1
        layouts[gpu] = Layout(tp=tp, dp=dp,
                              extra_args=_keep(args) + _json_args(preset.get("json_args")),
                              env=tuple(_env(preset.get("env"), "preset env").items()))
    return layouts


def _rendered_layout(r: dict, variant: str, spec_flags: set[str]) -> tuple[Layout, bool] | None:
    """(layout, expert parallel) of one of the site's resolved single-node
    commands (recommended_command, /<model>/hw/<hw>.json): what the recipe runs
    on that GPU, as the site renders it. None for another checkpoint
    variant, a multi-node or P/D command, or one that is not a plain
    `vllm serve`. The speculative flags stay with the recipe's speculative
    decoding (used only where it pays)."""
    if not isinstance(r, dict) or r.get("variant") not in (None, "", variant):
        return None
    if not str(r.get("strategy", "")).startswith("single_node") or _positive(r.get("node_count") or 1) != 1:
        return None
    argv = r.get("argv")
    if not isinstance(argv, list) or len(argv) < 3 or argv[:2] != ["vllm", "serve"]:
        return None
    try:
        raw = _strs(argv[3:], "rendered argv")
        env = _env(r.get("env"), "rendered env")
    except ValueError:
        return None
    flags = {g[0] for g in _flag_groups(raw)}
    args = tuple(t for g in _flag_groups(_keep(raw)) if g[0] not in spec_flags for t in g)
    return (Layout(tp=_positive(_flag_value(raw, "--tensor-parallel-size")) or 1,
                   dp=_positive(_flag_value(raw, "--data-parallel-size")) or 1,
                   extra_args=args, env=tuple(env.items())),
            EXPERT_PARALLEL_FLAG in flags)


def _overrides(doc: dict) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[tuple[str, str], ...]]]:
    """hardware_overrides per catalog GPU label: nvidia < generation < the GPU's own id."""
    overrides = doc.get("hardware_overrides") or {}
    by_gpu = {v: k for k, v in HARDWARE_GPU.items()}
    args_out: dict[str, tuple[str, ...]] = {}
    env_out: dict[str, tuple[tuple[str, str], ...]] = {}
    for gpu, generation in GPU_GENERATION.items():
        merged: dict[str, tuple[str, ...]] = {}
        env: dict[str, str] = {}
        for key in ("nvidia", generation, by_gpu.get(gpu, "")):
            o = overrides.get(key) if key else None
            if not isinstance(o, dict):
                continue
            for g in _flag_groups(_keep(_strs(o.get("extra_args"), f"hardware_overrides.{key}"))):
                merged[g[0]] = g
            env.update(_env(o.get("extra_env"), f"hardware_overrides.{key}.extra_env"))
        if merged:
            args_out[gpu] = tuple(t for g in merged.values() for t in g)
        if env:
            env_out[gpu] = tuple(env.items())
    return args_out, env_out


def _multi_node_strategies(doc: dict) -> tuple[str, ...]:
    """The multi-node strategies the site offers this model (its alternatives
    and presets), e.g. multi_node_tp_pp for TP inside a node + PP across."""
    found = {k for k in ((doc.get("recommended_command") or {}).get("alternatives") or {})
             if str(k).startswith("multi_node_")}
    for p in (doc.get("presets") or {}).values():
        if isinstance(p, dict) and str(p.get("strategy", "")).startswith("multi_node_"):
            found.add(str(p["strategy"]))
    for s in doc.get("compatible_strategies") or ():
        if str(s).startswith("multi_node_"):
            found.add(str(s))
    return tuple(sorted(found))


def from_json(doc: dict, model_id: str, architecture: str = "",
              renderings: dict[str, dict] | None = None) -> Recipe:
    """The platform's Recipe for a recipes.vllm.ai recipe document.

    `renderings`: the site's resolved command per hardware id
    (/<model>/hw/<hw>.json, read by _read); with the recipe's own
    recommended_command they give the layout for every EC2 GPU type the site
    renders the model on. A default preset counts where there is no
    rendering (the renderings bake it in)."""
    meta, model = doc.get("meta") or {}, doc["model"]
    if not isinstance(model, dict) or not isinstance(meta, dict):
        raise ValueError("model/meta is not a mapping")
    page_id = str(doc.get("hf_id") or model.get("model_id") or model_id)
    image = _image(model)
    tool, reasoning, feature_args, notes, spec = _features(doc)
    variant_key, variant = _variant(doc, model_id, page_id)

    env = _env(model.get("base_env"), "model.base_env")
    if model.get("default_frontend") == "rust" and model.get("rust_frontend") != "unsupported":
        env.setdefault("VLLM_USE_RUST_FRONTEND", "1")
    env.update(_env(variant.get("extra_env"), "variant extra_env"))
    if image:
        env.setdefault("LD_LIBRARY_PATH", CUDA_COMPAT_LD_LIBRARY_PATH)   # a recipe's own path wins

    recommended_strategy = str((doc.get("recommended_command") or {}).get("strategy", ""))
    strategies = [recommended_strategy] if recommended_strategy != "pd_cluster" else []
    strategies += [str(p.get("strategy", "")) for p in (doc.get("presets") or {}).values()
                   if isinstance(p, dict) and p.get("hardware") in HARDWARE_GPU
                   and p.get("strategy") != "pd_cluster"]
    hardware = meta.get("hardware") or {}
    gpu_args, gpu_env = _overrides(doc)
    layouts = _layouts(doc, variant_key)
    rendered_ep = False
    spec_flags = {_SPECULATIVE} | {g[0] for f in (doc.get("features") or {}).values()
                                   for g in _flag_groups(tuple(str(a) for a in ((f or {}).get("args") or ())))
                                   if _SPECULATIVE in ((f or {}).get("args") or ())}
    rc = doc.get("recommended_command") or {}
    for hw, r in {str(rc.get("hardware") or ""): rc, **(renderings or {})}.items():
        found = _rendered_layout(r, variant_key, spec_flags) if hw in HARDWARE_GPU else None
        if found is not None:
            layouts[HARDWARE_GPU[hw]], ep = found
            rendered_ep = rendered_ep or (ep and found[0].gpus > 1)
    if any(p.get("hardware") not in HARDWARE_GPU or str(p.get("strategy", "")).startswith("multi_node")
           for p in (doc.get("presets") or {}).values() if isinstance(p, dict)):
        notes.append("Presets for GPUs EC2 does not offer, or for several nodes, are not used.")
    return Recipe(
        architecture=architecture or page_id,
        source=f"{SITE}/{page_id}",
        checked=str(meta.get("date_updated") or meta.get("date_added") or ""),
        image=image,
        expert_parallel=rendered_ep or any(s.endswith(_EXPERT_PARALLEL_STRATEGIES) for s in strategies),
        tool_call_parser=tool,
        reasoning_parser=reasoning,
        speculative=spec,
        extra_args=_keep(_strs(model.get("base_args"), "model.base_args")) + feature_args
                   + _keep(_strs(variant.get("extra_args"), "variant extra_args")),
        extra_env=tuple(env.items()),
        layouts=MappingProxyType(layouts),
        gpu_args=MappingProxyType(gpu_args),
        gpu_env=MappingProxyType(gpu_env),
        unsupported_gpus=tuple(sorted(gpu_name(HARDWARE_GPU[h]) for h, s in hardware.items()
                                      if s == "unsupported" and h in HARDWARE_GPU)),
        notes=tuple(notes),
        default_hardware=str((doc.get("recommended_command") or {}).get("hardware") or ""),
        multi_node_strategies=_multi_node_strategies(doc),
        documented_hardware=tuple(str(h) for h, s in hardware.items() if s != "unsupported"),
        verified_hardware=tuple(str(h) for h, s in hardware.items() if s == "verified"),
        rendered_hardware=tuple(str(h) for h in ((doc.get("recommended_command") or {}).get("by_hardware") or {})),
    )


# --------------------------------------------------------------------------- #
# Disaggregated (prefill/decode) recipes                                      #
# --------------------------------------------------------------------------- #
# The generic recipe above is one command for every serving tier. The site's
# pd_cluster rendering is different: it gives each pool its own arguments,
# environment and parallelism (decode may use FULL_DECODE_ONLY CUDA graphs, a
# different --max-num-seqs or a DEP layout). new-model reads that rendering for
# the GPU type it is about to deploy instead of reusing the aggregated recipe.

# Environment the LLMDDisaggEndpoint RGD sets itself, or that only makes sense
# in the site's own two-host launcher. Everything else is the recipe's.
_PLATFORM_DISAGG_ENV = frozenset({
    "CUDA_VISIBLE_DEVICES", "VLLM_NIXL_SIDE_CHANNEL_HOST", "VLLM_NIXL_SIDE_CHANNEL_PORT",
    "VLLM_HOST_IP", "UCX_TLS",
})


def _positive(value) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0


def _role_env(value, what: str) -> tuple[tuple[str, str], ...]:
    """The role's environment minus the platform's NIXL/host wiring and any
    unresolved $PLACEHOLDER (the site's multi-node launcher's)."""
    env = _env(value, what)
    return tuple((k, v) for k, v in env.items()
                 if k not in _PLATFORM_DISAGG_ENV
                 and "$" not in v)


def _role_args(role: dict, what: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(all, applied) vLLM arguments of one PD role. `argv` is the site's
    rendered command, so it includes the model's base flags, its features and
    the strategy's own flags; the platform's fields are removed from `applied`."""
    argv = role.get("argv")
    if not isinstance(argv, list) or len(argv) < 3 or argv[:2] != ["vllm", "serve"] \
            or not all(isinstance(a, str) for a in argv):
        raise ValueError(f"{what} has no rendered vllm serve argv")
    raw = _strs(argv[3:], f"{what}.argv")
    # LLMDDisaggEndpoint owns the NIXL wiring, so a role's KV-transfer flag is
    # not copied (the aggregated tiers keep whatever their recipe states).
    applied = tuple(t for g in _flag_groups(_keep(raw)) if g[0] != "--kv-transfer-config" for t in g)
    return raw, applied


def _role_layout(doc: dict, role_name: str) -> tuple[Layout, bool]:
    role = doc.get(role_name)
    if not isinstance(role, dict):
        raise ValueError(f"pd_cluster has no {role_name} role")
    what = f"pd_cluster.{role_name}"
    raw, applied = _role_args(role, what)
    tp = _positive(role.get("tp")) or _positive(_flag_value(raw, "--tensor-parallel-size"))
    dp = (_positive(role.get("dpSize")) or _positive(role.get("dpLocal"))
          or _positive(_flag_value(raw, "--data-parallel-size")) or 1)
    if not tp:
        raise ValueError(f"{what} has no tensor-parallel width")
    nodes = _positive(role.get("nodes"))
    if nodes > 1:
        raise ValueError(f"{what} is a {nodes}-node pool; LLMDDisaggEndpoint runs one node per pool")
    env = dict(_role_env(doc.get("env"), "pd_cluster.env"))
    env.update(dict(_role_env(role.get("env"), f"{what}.env")))
    parallelism = str(role.get("parallelism", ""))
    expert = parallelism in ("tep", "dep") or any(
        g[0] == EXPERT_PARALLEL_FLAG for g in _flag_groups(raw))
    return Layout(tp=tp, dp=dp, extra_args=applied, env=tuple(env.items())), expert


def disaggregated_from_json(doc: dict, model_id: str, gpu: str = "", source: str = "") -> Disaggregated:
    """The platform's prefill/decode recipe for one GPU type, from the site's
    `pd_cluster` rendering. The platform owns the model id, TP/DP fields,
    parsers, ports and NIXL wiring; `_keep` removes those from the role args."""
    if not isinstance(doc, dict) or doc.get("strategy") != "pd_cluster":
        raise ValueError("not a pd_cluster rendering")
    prefill, prefill_ep = _role_layout(doc, "prefill")
    decode, decode_ep = _role_layout(doc, "decode")
    return Disaggregated(prefill=prefill, decode=decode,
                         prefill_expert_parallel=prefill_ep, decode_expert_parallel=decode_ep,
                         source=source or f"{SITE}/{model_id}")


def lookup_disaggregated(model_id: str, gpu: str, default_hardware: str = "") -> Disaggregated | None:
    """The recipe's prefill/decode pools for `gpu`, read once per model and
    GPU type; None when the site has no PD rendering for it."""
    if not _HF_MODEL_ID.match(model_id or "") or gpu not in CATALOG_HARDWARE:
        return None
    key = (model_id, gpu)
    if key not in _DISAGG_CACHE:
        found, note = _read_disaggregated(model_id, gpu, default_hardware)
        if found is not None:
            found = replace(found, prefill=_layout_for_image(model_id, found.prefill),
                            decode=_layout_for_image(model_id, found.decode))
        _DISAGG_CACHE[key] = (found, note)
    return _DISAGG_CACHE[key][0]


def _args_for_image(model_id: str, tokens: tuple[str, ...]) -> tuple[str, ...]:
    """A rendering's arguments without the options the model's image rejects
    (image_check), and for a model using its base model's recipe without
    _NOT_INHERITED."""
    if page_of(model_id) != model_id:
        tokens = _without_inherited(tokens)
    recipe = _CACHE.get(model_id, (None, ""))[0]
    if recipe is None or not recipe.image:
        return tokens
    from . import image_check
    return image_check.check_args(tokens, recipe.image)


def _layout_for_image(model_id: str, layout: Layout) -> Layout:
    return replace(layout, extra_args=_args_for_image(model_id, layout.extra_args))


def disaggregated_for(recipe: Recipe | None, model_id: str, gpu: str) -> Disaggregated | None:
    """`recipe`'s own PD pools for `gpu`, else the site's rendering. Without a
    base recipe there is nothing to apply the PD rendering to."""
    if recipe is None:
        return None
    local = (getattr(recipe, "disaggregated", {}) or {}).get(gpu) if recipe else None
    if local is not None:
        return local
    return lookup_disaggregated(model_id, gpu,
                                default_hardware=getattr(recipe, "default_hardware", "") if recipe else "")


def lookup_disaggregated_note(model_id: str, gpu: str) -> str:
    """Why lookup_disaggregated() returned None, when that is worth saying."""
    return _DISAGG_CACHE.get((model_id, gpu), (None, ""))[1]


def _read_disaggregated(model_id: str, gpu: str, default_hardware: str) -> tuple[Disaggregated | None, str]:
    hw = CATALOG_HARDWARE[gpu]
    legacy = f"{SITE}/{page_of(model_id)}/strategies/pd_cluster.json"
    if hw == default_hardware:
        source, url = legacy, legacy
    else:
        source = f"{SITE}/{page_of(model_id)}/hw/{hw}/strategies/pd_cluster.json"
        url = source
    try:
        doc = _fetch(url)
        if doc is None and url != legacy:
            # The default-hardware rendering lives at the legacy path.
            candidate = _fetch(legacy)
            if isinstance(candidate, dict) and candidate.get("hardware") == hw:
                doc, source = candidate, legacy
    except RecipeUnavailable as e:
        return None, f"could not reach the disaggregated recipe on recipes.vllm.ai ({e})"
    if doc is None:
        return None, f"recipes.vllm.ai has no pd_cluster recipe for {gpu}"
    try:
        return disaggregated_from_json(doc, model_id, gpu, source), ""
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        return None, f"could not read the disaggregated recipe for {model_id} on {gpu} ({e})"


# --------------------------------------------------------------------------- #
# Multi-node (tensor parallel within a node, pipeline parallel across nodes)   #
# --------------------------------------------------------------------------- #
# MultiNodeEndpoint is the site's multi_node_tp_pp strategy. Other multi-node
# strategies (multi_node_tp/tep/dep) put all tensor/data parallelism across
# nodes, which this platform's RGD does not run; the recipe still documents
# them, and the output says so instead of claiming there is no multi-node
# recipe.

_MN_STRATEGIES = ("multi_node_tp_pp", "multi_node_tp", "multi_node_tep")
_MN_PLATFORM_FLAGS = frozenset({"--nnodes", "--node-rank", "--master-addr", "--headless"})


def _multi_node_from_json(doc: dict, model_id: str, source: str = "") -> MultiNodeRecipe:
    strategy = str((doc or {}).get("strategy", ""))
    if strategy not in _MN_STRATEGIES:
        raise ValueError(f"not a multi-node rendering this platform runs: {strategy or 'unknown'}")
    argv = doc.get("head_argv")
    if not isinstance(argv, list) or len(argv) < 3 or argv[:2] != ["vllm", "serve"] \
            or not all(isinstance(a, str) for a in argv):
        raise ValueError(f"{strategy} has no rendered vllm serve head_argv")
    raw = _strs(argv[3:], f"{strategy}.head_argv")
    return MultiNodeRecipe(
        strategy=strategy,
        tp=_positive(_flag_value(raw, "--tensor-parallel-size")),
        pp=_positive(_flag_value(raw, "--pipeline-parallel-size")) or 1,
        extra_args=_keep(raw, _MN_PLATFORM_FLAGS),
        env=_role_env(doc.get("env"), f"{strategy}.env"),
        expert_parallel=any(g[0] == EXPERT_PARALLEL_FLAG for g in _flag_groups(raw)),
        source=source or f"{SITE}/{model_id}",
    )


def lookup_multi_node(model_id: str, gpu: str, nodes: int = 2,
                      default_hardware: str = "", strategy: str = "multi_node_tp_pp") -> MultiNodeRecipe | None:
    """The recipe's multi-node rendering for `gpu` and `strategy`, read once
    per model/GPU/strategy (the site renders one node count per strategy:
    the same document whatever `nodes` is); None when the site does not
    offer one."""
    if not _HF_MODEL_ID.match(model_id or "") or gpu not in CATALOG_HARDWARE \
            or strategy not in _MN_STRATEGIES:
        return None
    key = (model_id, gpu, strategy)
    if key not in _MULTI_CACHE:
        found, note = _read_multi_node(model_id, gpu, nodes, default_hardware, strategy)
        if found is not None:
            found = replace(found, extra_args=_args_for_image(model_id, found.extra_args))
        _MULTI_CACHE[key] = (found, note)
    return _MULTI_CACHE[key][0]


def lookup_multi_node_note(model_id: str, gpu: str, nodes: int = 2, strategy: str = "multi_node_tp_pp") -> str:
    return _MULTI_CACHE.get((model_id, gpu, strategy), (None, ""))[1]


def _read_multi_node(model_id: str, gpu: str, nodes: int, default_hardware: str,
                     strategy: str) -> tuple[MultiNodeRecipe | None, str]:
    hw = CATALOG_HARDWARE[gpu]
    legacy = f"{SITE}/{page_of(model_id)}/strategies/{strategy}.json"
    if hw == default_hardware:
        source, url = legacy, legacy
    else:
        source = f"{SITE}/{page_of(model_id)}/hw/{hw}/strategies/{strategy}.json"
        url = source
    try:
        doc = _fetch(url)
        if doc is None and url != legacy:
            candidate = _fetch(legacy)
            if isinstance(candidate, dict) and candidate.get("hardware") == hw:
                doc, source = candidate, legacy
    except RecipeUnavailable as e:
        return None, f"could not reach the multi-node recipe on recipes.vllm.ai ({e})"
    if doc is None:
        return None, f"recipes.vllm.ai has no {strategy} recipe for {gpu}"
    try:
        return _multi_node_from_json(doc, model_id, source), ""
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        return None, f"could not read the multi-node recipe for {model_id} on {gpu} ({e})"


def multi_node_for(recipe: Recipe | None, model_id: str, gpu: str,
                   nodes: int) -> tuple[MultiNodeRecipe | None, str]:
    """The recipe's multi-node rendering for `gpu`, or why there is none.

    MultiNodeEndpoint runs TP inside a node and PP across nodes: the site's
    multi_node_tp_pp. Its multi_node_tp/tep (TP across every GPU of the group)
    are used for their flags and environment; the layout stays the
    platform's, and the output says so. multi_node_dep needs data parallel
    across nodes, which the RGD does not run. The reason names what the
    recipe documents rather than claiming it documents nothing."""
    if recipe is None:
        return None, ""
    strategies = tuple(getattr(recipe, "multi_node_strategies", ()) or ())
    if not strategies:
        return None, "the recipe documents no multi-node layout"
    usable = [s for s in _MN_STRATEGIES if s in strategies]
    if not usable:
        return None, (f"the recipe documents only {', '.join(strategies)} (data parallel across nodes), "
                      f"which MultiNodeEndpoint does not run")
    errors = []
    for strategy in usable:
        mn = lookup_multi_node(model_id, gpu, nodes,
                               default_hardware=getattr(recipe, "default_hardware", ""), strategy=strategy)
        if mn is not None:
            return mn, ""
        note = lookup_multi_node_note(model_id, gpu, nodes, strategy)
        if note and not note.startswith("recipes.vllm.ai has no "):
            errors.append(note)            # unreachable, unreadable: say so
    if errors:
        return None, "; ".join(dict.fromkeys(errors))
    where = multi_node_gpus(recipe, model_id)
    on = f" (it has one for {', '.join(where)})" if where else ""
    return None, f"the recipe documents {', '.join(strategies)}, but has no multi-node rendering for {gpu}{on}"


_HW_CACHE: dict[str, dict] = {}


def _hw_doc(model_id: str, hw: str) -> dict:
    """The site's resolved command for `hw` (/<model>/hw/<hw>.json), read once;
    {} when it has none or cannot be reached."""
    url = f"{SITE}/{page_of(model_id)}/hw/{hw}.json"
    if url not in _HW_CACHE:
        try:
            _HW_CACHE[url] = _fetch(url) or {}
        except RecipeUnavailable:
            _HW_CACHE[url] = {}
    return _HW_CACHE[url]


def _renderings(doc: dict, model_id: str) -> dict[str, dict]:
    """The command the site resolves for every EC2 GPU type it renders the
    model on, read in parallel: the recipe's recommended_command for its
    default hardware, /<model>/hw/<hw>.json for the others. That page is what
    the site shows as verified on the GPU. A preset's `default: true` only
    orders the preset list (Ergo on H200: the page TP8, the first preset
    TP4 x DP2) and is used only for a GPU without a page (_layouts). The
    page is per checkpoint already."""
    from concurrent.futures import ThreadPoolExecutor
    rc = doc.get("recommended_command") or {}
    default = str(rc.get("hardware") or "")
    hws = [h for h in dict.fromkeys([default, *(rc.get("by_hardware") or {})]) if h in HARDWARE_GPU]

    def one(hw: str) -> dict:
        return rc if hw == default else _hw_doc(model_id, hw)
    if not hws:
        return {}
    with ThreadPoolExecutor(max_workers=len(hws)) as pool:
        return dict(zip(hws, pool.map(one, hws)))


def multi_node_gpus(recipe: Recipe, model_id: str) -> list[str]:
    """The EC2 GPU types the site renders a multi-node strategy for this model
    on, that MultiNodeEndpoint can use: the default hardware's from the recipe
    itself, the others from their /hw/<id>.json (read once each)."""
    out = []
    default = getattr(recipe, "default_hardware", "")
    for hw in dict.fromkeys([default, *getattr(recipe, "rendered_hardware", ())]):
        if hw not in HARDWARE_GPU:
            continue
        if hw == default:
            strategies = tuple(getattr(recipe, "multi_node_strategies", ()) or ())
        else:
            strategies = tuple(str(k) for k in (_hw_doc(model_id, hw).get("alternatives") or {}))
        if any(s in strategies for s in _MN_STRATEGIES):
            out.append(HARDWARE_GPU[hw])
    return sorted(out)
