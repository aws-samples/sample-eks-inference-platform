"""Model recipes: what a model needs to be served by vLLM.

A recipe records what the model's own serving guide on recipes.vllm.ai says:
the image (when no vLLM release supports the architecture yet), the parsers,
the flags it needs, and the serving layout per GPU type (vllm_recipes.py reads
it each time new-model runs). new-model applies it to the manifest. There are
no built-in recipes: every model, Ergo included, gets the site's, and a model
the site has no recipe for is served with the recommender's own layout.

Only what a source states goes in; a GPU type without a documented layout is
served with the recommender's own layout and a note.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping


# A model's own vLLM image is built for a newer CUDA than the GPU nodes' NVIDIA
# driver (Bottlerocket 1.70 ships 580.178, CUDA 13.0; the model-day images
# CUDA 13.2). Their kernels' PTX then cannot be compiled: "the provided PTX was
# compiled with an unsupported toolchain" (Ergo on B200, live 2026-12-03). Such
# images ship NVIDIA's forward compatibility libraries in /usr/local/cuda/compat
# (user-mode driver 595, CUDA 13.2); this path puts them first. Remove once the
# nodes' driver is 595 or newer: forward compatibility needs these libraries at
# least as new as the driver.
CUDA_COMPAT_LD_LIBRARY_PATH = "/usr/local/cuda/compat:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib"

_HF_MODEL_ID = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\Z")


@dataclass(frozen=True)
class Layout:
    """Parallelism on one node (tensor parallel x data parallel = GPUs), with
    the flags and environment the recipe gives this GPU type."""

    tp: int
    dp: int = 1
    extra_args: tuple[str, ...] = ()
    env:        tuple[tuple[str, str], ...] = ()

    @property
    def gpus(self) -> int:
        return self.tp * self.dp

    @property
    def label(self) -> str:
        """TP4 × DP2, TP8, or 1 GPU."""
        parts = [f"TP{self.tp}"] if self.tp > 1 else []
        if self.dp > 1:
            parts.append(f"DP{self.dp}")
        return " × ".join(parts) or "1 GPU"


@dataclass(frozen=True)
class Disaggregated:
    """The recipe's prefill/decode pools for one GPU type (its pd_cluster
    rendering): the site gives each role its own vLLM arguments, environment
    and parallelism."""

    prefill: Layout
    decode: Layout
    prefill_expert_parallel: bool = False
    decode_expert_parallel: bool = False
    source: str = ""

    @property
    def expert_parallel(self) -> bool:
        return self.prefill_expert_parallel or self.decode_expert_parallel


@dataclass(frozen=True)
class MultiNodeRecipe:
    """A recipes.vllm.ai multi-node rendering the platform can run: TP within
    a node, pipeline parallel across nodes (multi_node_tp_pp)."""

    strategy:      str
    tp:            int = 0
    pp:            int = 0
    extra_args:    tuple[str, ...] = ()
    env:           tuple[tuple[str, str], ...] = ()
    expert_parallel: bool = False
    source:        str = ""


@dataclass(frozen=True)
class Recipe:
    architecture:     str
    source:           str
    checked:          str                        # YYYY-MM-DD
    image:            str = ""                   # "" = the platform's vLLM image
    expert_parallel:  bool = False
    tool_call_parser: str = ""
    reasoning_parser: str = ""
    extra_args:       tuple[str, ...] = ()
    extra_env:        tuple[tuple[str, str], ...] = ()          # the vLLM container's environment (extraEnv)
    layouts:          Mapping[str, Layout] = field(default_factory=dict)   # by catalog GPU label
    # Flags and environment for one GPU type (by catalog GPU label), on top of
    # the above and of its layout: recipes.vllm.ai's hardware_overrides.
    gpu_args:         Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    gpu_env:          Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    unsupported_gpus: tuple[str, ...] = ()       # Karpenter GPU names the recipe marks unsupported
    notes:            tuple[str, ...] = ()
    # What the operator must see in the recommendation (image_check): an
    # image that could not be resolved, or whose options were not checked.
    warnings:         tuple[str, ...] = ()
    # The recipe's speculative decoding (a draft model): the flags, used only
    # where it pays (speculative.enabled); the draft's weights are looked up on
    # Hugging Face for the GPU memory.
    speculative:      tuple[str, ...] = ()
    # The site's hardware of its recommended_command: its PD rendering is at
    # /strategies/pd_cluster.json (other hardware: /hw/<id>/strategies/...).
    default_hardware: str = ""
    # Disaggregated prefill/decode recipes, by catalog GPU label.
    disaggregated:    Mapping[str, Disaggregated] = field(default_factory=dict)
    # Multi-node strategies the site offers for this model (its
    # recommended_command.alternatives and presets). multi_node_tp_pp is the
    # one MultiNodeEndpoint runs (TP inside a node, PP across nodes).
    multi_node_strategies: tuple[str, ...] = ()
    # The site's hardware ids the recipe documents (meta.hardware, not
    # "unsupported"), to say where a multi-node rendering exists.
    documented_hardware: tuple[str, ...] = ()
    # The hardware ids the site renders this recipe for (recommended_command.
    # by_hardware); each has /hw/<id>.json listing its strategies.
    rendered_hardware: tuple[str, ...] = ()
    # The hardware ids the site marks "verified" for this model (meta.hardware):
    # the GPUs the recipe was published for (choice.closeness).
    verified_hardware: tuple[str, ...] = ()


# The vLLM flags the recipe's endpoint fields turn into.
EXPERT_PARALLEL_FLAG = "--enable-expert-parallel"
REASONING_PARSER_FLAG = "--reasoning-parser"

def recipe_for(architecture: str, model_id: str = "") -> Recipe | None:
    """The model's recipe on recipes.vllm.ai (read once per model; None when it
    has none or the site cannot be reached, see vllm_recipes.lookup_note)."""
    if not _HF_MODEL_ID.match(model_id or ""):
        return None
    from . import vllm_recipes
    return vllm_recipes.lookup(model_id, architecture)


def layout_for(recipe: Recipe, gpu: str, total_gpus: int, tp_pin: int | None = None) -> Layout | None:
    """The recipe's layout for `gpu` on `total_gpus` of them, when it agrees
    with an explicit --tp (an explicit flag wins over the recipe). The
    recipe's engine (TP x DP) fills the node with as many data-parallel copies
    as fit exactly: the site renders TP2 for a 70B model on H100, and EC2 sells
    H100s by 8 (TP2 x DP4)."""
    from dataclasses import replace
    layout = recipe.layouts.get(gpu)
    if layout is None or total_gpus % layout.gpus:
        return None
    if tp_pin is not None and layout.tp != tp_pin:
        return None
    return layout if layout.gpus == total_gpus else replace(layout, dp=layout.dp * (total_gpus // layout.gpus))


# Catalog labels whose EC2 GPU name (DescribeInstanceTypes GpuInfo) is not
# their first word.
_EC2_GPU_NAMES = {"RTX PRO 6000": "RTX PRO Server 6000", "RTX PRO 4500": "RTX PRO 4500"}


def gpu_name(catalog_gpu: str) -> str:
    """Karpenter's karpenter.k8s.aws/instance-gpu-name for a catalog GPU label:
    EC2's GPU name, lower case, spaces as dashes, as Karpenter writes it
    ("H200 141GB" -> "h200", "RTX PRO 6000" -> "rtx-pro-server-6000";
    tests/test_karpenter_gpu_names.py)."""
    ec2 = next((name for label, name in _EC2_GPU_NAMES.items() if catalog_gpu.startswith(label)),
               catalog_gpu.split()[0])
    return ec2.replace(" ", "-").lower()


def documented_gpus(recipe: "Recipe | None") -> tuple[str, ...]:
    """The GPU types (Karpenter names) the recipe documents a layout for."""
    return tuple(sorted({gpu_name(g) for g in recipe.layouts})) if recipe else ()


def drop_unsupported(recipe: "Recipe | None", options: list, gpu_of) -> tuple[list, str]:
    """(options, a note): never a GPU type the recipe marks unsupported, unless
    every one that fits is. Which of the rest is recommended is
    choice.choose's: how close each GPU is to the recipe's is a fact there,
    not a filter."""
    if recipe is None or not recipe.unsupported_gpus or not options:
        return options, ""
    supported = [o for o in options if gpu_name(gpu_of(o)) not in recipe.unsupported_gpus]
    if supported:
        return supported, ""
    return options, (f"the model's recipe marks every GPU type that fits here unsupported "
                     f"({', '.join(recipe.unsupported_gpus)}).")


def flag_names(argv: list[str]) -> set[str]:
    """The vLLM flags named in raw arguments: `--a=1` and `--a 1` both name --a."""
    return {a.split("=", 1)[0] for a in argv if a.startswith("--")}


def _flag_groups(tokens: tuple[str, ...]) -> list[tuple[str, ...]]:
    """("--a", "1", "--switch", "--b", "x") -> [("--a", "1"), ("--switch",), ("--b", "x")]."""
    groups: list[list[str]] = []
    for tok in tokens:
        if tok.startswith("--") or not groups:
            groups.append([tok])
        else:
            groups[-1].append(tok)
    return [tuple(g) for g in groups]


def layout_extra_args(layout: Layout | None, user_flags: set[str]) -> list[str]:
    """A role's own flags (a disaggregated pool's layout), without the ones
    the user or the platform already sets."""
    if layout is None:
        return []
    return [t for flag, g in {g[0]: g for g in _flag_groups(layout.extra_args)}.items()
            if flag not in user_flags for t in g]


def recipe_extra_args(recipe: Recipe | None, user_flags: set[str], layout: Layout | None = None,
                      gpu: str = "") -> list[str]:
    """The recipe's raw flags, its layout's and its GPU type's, that the user
    does not pass. A flag given again later (the GPU type's) replaces the earlier
    value in place."""
    if recipe is None:
        return []
    tokens = (recipe.extra_args + (layout.extra_args if layout else ())
              + tuple(recipe.gpu_args.get(gpu, ())))
    return [t for flag, g in {g[0]: g for g in _flag_groups(tokens)}.items()
            if flag not in user_flags for t in g]


def recipe_env(recipe: Recipe | None, layout: Layout | None = None, gpu: str = "") -> tuple[tuple[str, str], ...]:
    """The recipe's environment, then its layout's, then its GPU type's (the
    later value wins)."""
    if recipe is None:
        return ()
    env = {**dict(recipe.extra_env), **(dict(layout.env) if layout else {}), **dict(recipe.gpu_env.get(gpu, ()))}
    return tuple(env.items())
