"""image_check.py: a recipe's image pinned to one build, its options checked
against that build.

A recipe names an image by tag (vllm/vllm-openai:amazon-fmr-ergo) and that
tag can be rebuilt: on 2026-12-13 it was, and the new build rejected options
the recipe still passes, so every pod stopped at argument parsing. new-model
therefore:

1. resolves the tag to the build it points to now and writes that digest
   (image_registry.py), so a restart never pulls another build;
2. leaves out every option of the recipe, or key of a JSON config option,
   that this build does not accept. What a build accepts comes from
   running ops/image/probe_vllm_flags.py in it once (ops/image/probe-image.sh),
   saved under image_flags/<digest>.json. A build with no probe is not changed;
   new-model says its options were not checked;
3. puts the image's CUDA forward compatibility libraries first only when the
   image's CUDA is newer than the one the nodes' driver serves (a CUDA 13.0
   image on driver 580 failed with CUDA error 803 with them first).
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from . import image_registry
from .recipes import CUDA_COMPAT_LD_LIBRARY_PATH, Layout, Recipe, _flag_groups

INDEX_DIR = Path(__file__).resolve().parent / "image_flags"
# The CUDA the GPU nodes' NVIDIA driver serves without forward compatibility:
# Bottlerocket aws-k8s-*-nvidia ships driver 580 (CUDA 13.0); seen live
# 580.178 (2026-12-03) and 580.196 (2026-12-16). Raise when the driver is 595+.
NODE_DRIVER_CUDA = (13, 0)


def _load_index(digest: str) -> dict | None:
    path = INDEX_DIR / f"{digest.removeprefix('sha256:')}.json"
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return doc if isinstance(doc, dict) and doc.get("digest") == digest else None


def _cuda(version: str) -> tuple[int, int] | None:
    parts = version.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


def _pinned(image: str, digest: str) -> str:
    return image if "@" in image else f"{image}@{digest}"


class _Filter:
    """Removes what one build does not accept."""

    def __init__(self, index: dict):
        self.options = set(index.get("options") or ())
        self.keys = {k: set(v) for k, v in (index.get("config_keys") or {}).items()}

    def _accepted(self, name: str) -> bool:
        return name in self.options or (name.startswith("--no-") and f"--{name[5:]}" in self.options)

    def _value(self, name: str, value: str) -> str:
        allowed = self.keys.get(name)
        try:
            config = json.loads(value) if allowed is not None else None
        except ValueError:
            return value
        if not isinstance(config, dict) or all(k in allowed for k in config):
            return value
        return json.dumps({k: v for k, v in config.items() if k in allowed}, separators=(",", ":"))

    def args(self, tokens: tuple[str, ...]) -> tuple[str, ...]:
        out: list[str] = []
        for group in _flag_groups(tuple(tokens)):
            name, _, inline = group[0].partition("=")
            if not name.startswith("--"):
                out += group
            elif not self._accepted(name):
                continue
            elif inline:
                out.append(f"{name}={self._value(name, inline)}")
            else:
                out += [name, *(self._value(name, v) for v in group[1:])]
        return tuple(out)


def check_args(tokens: tuple[str, ...], image: str) -> tuple[str, ...]:
    """The options of one argument list (a disaggregated role, a multi-node
    head) that `image` accepts; unchanged when the build has no probe."""
    info = image_registry.resolve(image) if image else None
    index = _load_index(info.digest) if info else None
    return _Filter(index).args(tuple(tokens)) if index else tuple(tokens)


def _filtered(recipe: Recipe, f: _Filter) -> Recipe:
    layouts = {gpu: Layout(tp=lay.tp, dp=lay.dp, extra_args=f.args(lay.extra_args), env=lay.env)
               for gpu, lay in recipe.layouts.items()}
    return replace(recipe, extra_args=f.args(recipe.extra_args), speculative=f.args(recipe.speculative),
                   layouts=layouts, gpu_args={g: f.args(a) for g, a in recipe.gpu_args.items()})


def _compat_env(recipe: Recipe, cuda_version: str) -> tuple[tuple[tuple[str, str], ...], str]:
    """The recipe's environment without the platform's compatibility path when
    the nodes' driver serves the image's CUDA itself."""
    cuda = _cuda(cuda_version)
    if cuda is None or cuda > NODE_DRIVER_CUDA:
        return recipe.extra_env, ""
    env = tuple((k, v) for k, v in recipe.extra_env if not (k == "LD_LIBRARY_PATH" and v == CUDA_COMPAT_LD_LIBRARY_PATH))
    if env == recipe.extra_env:
        return env, ""
    return env, (f"CUDA {cuda_version} in the image: the nodes' driver serves it, so the image's CUDA "
                 "compatibility libraries are not put first.")


def checked(recipe: Recipe) -> Recipe:
    """The recipe with its image pinned to the build it points to now, without
    the options that build rejects (see the module docstring)."""
    if not recipe.image:
        return recipe
    info = image_registry.resolve(recipe.image)
    if info is None:
        return replace(recipe, warnings=(*recipe.warnings, f"{recipe.image} could not be resolved to a build: "
                                         "it is written as a tag and its options are not checked."))
    image = _pinned(recipe.image, info.digest)
    notes = [f"{recipe.image} is pinned to the build it points to now, {info.digest[:19]}…"
             if image != recipe.image else f"{image} was checked."]
    env, compat_note = _compat_env(recipe, info.cuda_version)
    notes += [compat_note] if compat_note else []
    warnings = list(recipe.warnings)
    if _cuda(info.cuda_version) is None and ("LD_LIBRARY_PATH", CUDA_COMPAT_LD_LIBRARY_PATH) in env:
        warnings.append(f"{recipe.image}'s CUDA version could not be read: its CUDA compatibility libraries "
                        "are put first, which fails (CUDA error 803) if the nodes' driver already serves it.")
    if _load_index(info.digest) is None:
        warnings.append(f"The recipe's options were not checked against {info.digest[:19]}…: "
                        f"ops/image/probe-image.sh {recipe.image.split('@')[0]}.")
    out = replace(recipe, image=image, extra_env=env, notes=(*recipe.notes, *notes), warnings=tuple(warnings))
    index = _load_index(info.digest)
    return _filtered(out, _Filter(index)) if index else out
