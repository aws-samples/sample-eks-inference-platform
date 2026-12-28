"""Can the platform's vLLM image load the model's architecture?

A vLLM release serves the architectures in its model registry: the keys of
the mappings in vllm/model_executor/models/registry.py at the release tag. The
platform's image is vllm/vllm-openai:<vllm_image_tag> (Terraform,
terraform/30.eks/30.cluster/locals.tf). A model newer than that release cannot
start on it: vLLM stops while reading the config ("Transformers does not
recognize this architecture") and the pod restarts on its GPU node forever
(Qwen/Qwen4-35B-A3B on v0.33.0, live 2026-12-05).

new-model asks this before it writes a manifest. Not checked: an image chosen
for the model (its recipe's, or --vllm-image), a model that ships its own
modelling code (config.json auto_map: vLLM's Transformers backend runs it), and
anything when the registry cannot be read (then nothing is known, and new-model
goes on as before).
"""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from pathlib import Path

from .model import _SSL_CONTEXT   # the CA bundle that works for Hugging Face here

REGISTRY_URL = "https://raw.githubusercontent.com/vllm-project/vllm/{tag}/vllm/model_executor/models/registry.py"
TIMEOUT_S = 10
LOCALS_TF = Path(__file__).resolve().parents[3] / "terraform" / "30.eks" / "30.cluster" / "locals.tf"
_TAG = re.compile(r'^\s*vllm_image_tag\s*=\s*"([^"]+)"', re.M)
# `"LlamaForCausalLM": ("llama", "LlamaForCausalLM"),` - a served architecture.
# (`_PREVIOUSLY_SUPPORTED_MODELS` maps names to a version string: not served.)
_ENTRY = re.compile(r'^\s*"([A-Za-z_][A-Za-z0-9_]*)"\s*:\s*\(', re.M)
_SAFE_TAG = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")

_CACHE: dict[str, frozenset[str] | None] = {}


def clear_cache() -> None:
    _CACHE.clear()


def platform_vllm_tag() -> str:
    """The platform image's vLLM tag ("" when the Terraform file is not there)."""
    try:
        m = _TAG.search(LOCALS_TF.read_text(encoding="utf-8"))
    except OSError:
        return ""
    return m.group(1) if m else ""


def parse_registry(text: str) -> frozenset[str]:
    return frozenset(_ENTRY.findall(text))


def _fetch_registry(tag: str) -> str | None:
    if not _SAFE_TAG.match(tag or ""):
        return None
    req = urllib.request.Request(REGISTRY_URL.format(tag=tag), headers={"User-Agent": "ai-platform-new-model"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S, context=_SSL_CONTEXT) as resp:
            return resp.read(8 * 1024 * 1024).decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def supported_architectures(tag: str) -> frozenset[str] | None:
    """The architectures vLLM `tag` serves; None when that cannot be read."""
    if tag not in _CACHE:
        text = _fetch_registry(tag)
        archs = parse_registry(text) if text else frozenset()
        _CACHE[tag] = archs or None          # an empty parse means a file we do not understand
    return _CACHE[tag]


def unsupported_reason(model, image: str) -> str:
    """Why the platform image cannot serve `model` ("" when it can, or when that
    is not known)."""
    arch = getattr(model, "architecture", "") or ""
    if image or not arch or getattr(model, "has_remote_code", False):
        return ""
    tag = platform_vllm_tag()
    archs = supported_architectures(tag) if tag else None
    if archs is None or arch in archs:
        return ""
    return (f"{model.model_id}: its architecture {arch} is not in vLLM {tag}, the platform's serving image "
            f"(vllm/vllm-openai:{tag}). Deployed on it, the model would stop while loading and restart on its "
            f"GPU node forever.")


def explain(model_id: str, reason: str, card_image: str = "") -> str:
    """The message new-model stops with: what happened and the ways out
    (`card_image`: the vLLM image the model card runs it with, card.py)."""
    card = ((f"    - the model card runs it with {card_image}: --vllm-image {card_image} (read from the card: "
             f"check it);",) if card_image else ())
    return "\n".join((
        f"error: {reason}",
        "  The model is newer than the platform's vLLM release. Either:",
        *card,
        "    - serve it from an image that supports it: --vllm-image IMAGE. The model's authors often publish one",
        "      with the model (e.g. vllm/vllm-openai:<model-family>; see the model card), or use the latest",
        "      vLLM build, vllm/vllm-openai:nightly;",
        "    - or wait for a vLLM release that includes it (the platform's image follows vLLM releases).",
        "  If you know the platform's image loads it anyway (for example through vLLM's Transformers backend),",
        f"  name it to go ahead: --vllm-image vllm/vllm-openai:{platform_vllm_tag() or '<tag>'}",
        f"  recipes.vllm.ai has no recipe for {model_id} that names an image; with one, new-model uses it.",
    ))
