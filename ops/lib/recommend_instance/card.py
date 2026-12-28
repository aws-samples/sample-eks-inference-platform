"""The model card's `vllm serve` command and image, as suggestions.

Many models without a recipe on recipes.vllm.ai say on their card how to serve
them. The card is text anyone with write access to the repo can change, and a
manifest new-model writes is committed and deployed, so what the card says is
shown and never applied unasked:

- flags: only those a probed vLLM build accepts (image_flags/), without the
  ones the platform sets itself (vllm_recipes.PLATFORM_FLAGS) and those that
  are not in the allow-list _ALLOWED (scheduling and caching, plain values).
  --use-card-flags adds them to extraArgs, before the operator's --extra-arg.
- --trust-remote-code: never taken from the card; the note says to add it
  with --extra-arg after reading the model's code.
- the image: only a vLLM project image (vllm_recipes.TRUSTED_RECIPE_IMAGE),
  named in the stop message for a model the platform's vLLM cannot serve; the
  operator passes it with --vllm-image.
- with a recipe the card is only a cross-check: the flags it passes that the
  recipe does not.
"""
from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from .catalog import HF_RAW_FILE
from .model import _http_get_text
from .recipes import _flag_groups

MAX_CARD_BYTES = 512_000
MAX_VALUE_CHARS = 2_000
TRUST_REMOTE_CODE = "--trust-remote-code"
# The only flags taken from a card (an allow-list: the card is anyone's text):
# scheduling and caching, with a plain value. None: a switch without a value; a
# set: its values. Anything else the card passes is named as left out: sizing
# (dtype, quantization, KV cache), paths, other repos and code are new-model's
# or the operator's (--extra-arg).
_INT = re.compile(r"\A[0-9]{1,9}\Z")
_ALLOWED: dict[str, object] = {
    "--enable-prefix-caching": None, "--no-enable-prefix-caching": None,
    "--enable-chunked-prefill": None, "--no-enable-chunked-prefill": None,
    "--enforce-eager": None, "--async-scheduling": None, "--disable-log-requests": None,
    "--disable-log-stats": None, "--disable-custom-all-reduce": None,
    "--max-num-seqs": _INT, "--max-num-batched-tokens": _INT, "--block-size": _INT,
    "--max-seq-len-to-capture": _INT, "--long-prefill-token-threshold": _INT,
    "--max-num-partial-prefills": _INT, "--max-long-partial-prefills": _INT,
    "--tokenizer-mode": {"auto", "slow", "mistral", "hf"}, "--config-format": {"auto", "hf", "mistral"},
    "--generation-config": {"auto", "vllm"},
    "--speculative-config": "speculative",     # speculative.checked, and no draft model of another repo
}
_FENCE = re.compile(r"^(```|~~~)[^\n]*\n(.*?)^\1", re.M | re.S)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# A shell variable set in a code block (MODEL_PATH=org/model) and its uses.
_ASSIGN = re.compile(r"\A\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(\S+)\s*\Z")
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_PARSER = re.compile(r"\A[A-Za-z0-9_.-]{1,64}\Z")
_VLLM_SERVE = ("vllm", "serve")
_API_SERVER = "vllm.entrypoints.openai.api_server"


@dataclass(frozen=True)
class Suggestion:
    flags: tuple[str, ...] = ()            # tokens, in the card's order
    trust_remote_code: bool = False
    refused: tuple[str, ...] = ()          # flag names left out (not in _ALLOWED)
    image: str = ""                        # a vLLM project image the card runs it with
    tool_parser: str = ""                  # --tool-call-parser
    reasoning_parser: str = ""             # --reasoning-parser


@lru_cache(maxsize=1)
def known_flags() -> frozenset[str]:
    """Every option a probed vLLM build accepts (image_flags/*.json)."""
    found: set[str] = set()
    for path in (Path(__file__).resolve().parent / "image_flags").glob("*.json"):
        try:
            found |= set(json.loads(path.read_text(encoding="utf-8")).get("options") or ())
        except (ValueError, OSError, AttributeError):
            continue
    return frozenset(found)


def _commands(text: str):
    """Each command line in the card's code blocks, continuation lines joined,
    as tokens (a line shlex cannot split is skipped)."""
    for block in _FENCE.finditer(text or ""):
        names: dict[str, str] = {}
        for line in block.group(2).replace("\\\r\n", " ").replace("\\\n", " ").splitlines():
            assigned = _ASSIGN.match(line)
            if assigned:
                names[assigned.group(1)] = assigned.group(2).strip("'\"")
                continue
            line = _VAR.sub(lambda v: names.get(v.group(1) or v.group(2), v.group(0)), line)
            try:
                yield shlex.split(line, comments=True)
            except ValueError:
                continue


def _same_model(name: str, model_id: str) -> bool:
    return name.lower() == model_id.lower()


def _args_for(tokens: list[str], model_id: str) -> tuple[list[str], str] | None:
    """(the arguments after the model, the image) when `tokens` serve `model_id`."""
    from .vllm_recipes import trusted_recipe_image
    for i in range(len(tokens) - 1):
        if tuple(tokens[i:i + 2]) == _VLLM_SERVE and all("=" in t for t in tokens[:i]):
            rest = tokens[i + 2:]
            if rest and not rest[0].startswith("-"):
                return (rest[1:], "") if _same_model(rest[0], model_id) else None
            return (rest, "") if _model_flag(rest, model_id) else None
    if tokens[:2] == ["docker", "run"]:
        for i, t in enumerate(tokens):
            if trusted_recipe_image(t) or re.match(r"\A(?:docker\.io/)?vllm/", t):
                rest = tokens[i + 1:]
                image = t if trusted_recipe_image(t) else ""
                if rest and not rest[0].startswith("-"):           # the image's entrypoint is vllm serve
                    return (rest[1:], image) if _same_model(rest[0], model_id) else None
                return (rest, image) if _model_flag(rest, model_id) else None
    if _API_SERVER in tokens and _model_flag(tokens, model_id):
        return tokens[tokens.index(_API_SERVER) + 1:], ""
    return None


def _model_flag(tokens: list[str], model_id: str) -> bool:
    for i, t in enumerate(tokens):
        if t == "--model" and i + 1 < len(tokens):
            return _same_model(tokens[i + 1], model_id)
        if t.startswith("--model="):
            return _same_model(t.partition("=")[2], model_id)
    return False


def _allowed(name: str, values: list[str]) -> bool:
    """Whether a card's flag and its values are one new-model takes (_ALLOWED)."""
    kind = _ALLOWED.get(name, False)
    if kind is False or name not in known_flags():
        return False
    if kind is None:
        return not values
    if len(values) != 1:
        return False
    if kind == "speculative":
        from . import speculative
        try:
            speculative.checked((name, values[0]))
            return "model" not in json.loads(values[0])
        except ValueError:
            return False
    return bool(kind.match(values[0])) if hasattr(kind, "match") else values[0] in kind


def _suggestion(args: list[str]) -> Suggestion:
    from .vllm_recipes import PLATFORM_FLAGS
    flags: list[str] = []
    refused: list[str] = []
    trust = False
    parsers = {"--tool-call-parser": "", "--reasoning-parser": ""}
    for group in _flag_groups(tuple(args)):
        head, eq, inline = group[0].partition("=")
        name = head.replace("_", "-")
        values = [inline] if eq else list(group[1:])
        if not name.startswith("--") or any(_CONTROL.search(t) or len(t) > MAX_VALUE_CHARS for t in group):
            continue
        if name in parsers:
            if len(values) == 1 and _PARSER.match(values[0]):
                parsers[name] = values[0]
        elif name == TRUST_REMOTE_CODE:
            trust = True
        elif name in PLATFORM_FLAGS or name == "--model":
            continue
        elif _allowed(name, values):
            flags += [name, *values]
        else:
            refused.append(name)
    return Suggestion(tuple(flags), trust, tuple(dict.fromkeys(refused)),
                      tool_parser=parsers["--tool-call-parser"], reasoning_parser=parsers["--reasoning-parser"])


def parse(text: str, model_id: str) -> Suggestion:
    """The flags of the card's first command serving `model_id` that passes
    any, and the vLLM image of any of them."""
    found = [f for f in (_args_for(t, model_id) for t in _commands(text)) if f is not None]
    image = next((img for _, img in found if img), "")
    for args, _ in found:
        s = _suggestion(args)
        if s.flags or s.trust_remote_code or s.refused or s.tool_parser or s.reasoning_parser:
            return replace(s, image=image)
    return Suggestion(image=image)


def read(model_id: str, token: str | None) -> Suggestion:
    """The suggestion from the model's README.md; none when it cannot be read."""
    text = _http_get_text(HF_RAW_FILE.format(model_id, "README.md"), token, MAX_CARD_BYTES)
    return parse(text, model_id) if text else Suggestion()


def _names(tokens) -> set[str]:
    return {g[0].partition("=")[0].replace("_", "-") for g in _flag_groups(tuple(tokens))}


def note(s: Suggestion, recipe, *, applied: bool) -> str:
    """What the summary says about the card ("" when nothing)."""
    if recipe is not None:
        has = _names(recipe.extra_args) | _names(getattr(recipe, "speculative", ()) or ())
        for lay in (getattr(recipe, "layouts", None) or {}).values():
            has |= _names(lay.extra_args)
        extra = [g for g in _flag_groups(s.flags) if g[0].partition("=")[0] not in has]
        if not extra:
            return ""
        words = " ".join(t for g in extra for t in g)
        return f"The model card also passes {words}, which the recipe does not (not applied)."
    parts = []
    named = [f"{what} {v}" for what, v in (("--tool-call-parser", s.tool_parser),
                                            ("--reasoning-parser", s.reasoning_parser)) if v]
    if named:
        parts.append(f"The model card names {' and '.join(named)}" +
                     (": used (--use-card-flags)." if applied else ": not applied; --use-card-flags uses them."))
    if s.flags:
        words = " ".join(shlex.quote(t) for t in s.flags)
        parts.append(f"The model card's vLLM flags {words} were added to extraArgs (--use-card-flags)." if applied
                     else f"The model card serves it with {words}: not applied (a card is not a recipe); "
                          f"--use-card-flags adds them to extraArgs.")
    if s.trust_remote_code:
        parts.append("The card runs it with --trust-remote-code: read the model's code, then add "
                     "--extra-arg --trust-remote-code.")
    if s.refused:
        parts.append(f"Not taken from the card: {' '.join(s.refused)} (new-model takes only scheduling and "
                     f"caching flags from a card; pass others with --extra-arg if you mean them).")
    return " ".join(parts)
