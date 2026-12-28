"""The tool-call and reasoning parsers a manifest names (toolCallParser,
reasoningParser).

In order: --tool-call-parser; the model's recipe; the chat template's markers;
the architecture. The template says how the model writes a tool call, which
the architecture does not: fine-tunes of Qwen3.5 and Qwen3.8 keep
Qwen3ForCausalLM-like architectures but write
<tool_call><function=NAME><parameter=ARG> (vLLM's qwen3_coder parser), where
Qwen2.5 and Qwen3 write JSON inside <tool_call> (hermes). Until 2026-12-19 all
of them got hermes, which finds no JSON in the first format: tool calls came
back as text.

The template is external data: it is only searched for the fixed strings in
MARKERS, never rendered. The names written are vLLM v0.33.0's registered
parsers: re-check them when the platform's vllmImage changes.
"""
from __future__ import annotations

from dataclasses import dataclass

# Strings whose presence in a chat template says how the model writes tool
# calls and thinking.
MARKERS = ("<tool_call>", "<function=", "<parameter=", "<think>", "</think>")
_XML_TOOL_CALL = ("<function=", "<parameter=")   # qwen3_coder
_THINKING = ("<think>", "</think>")

# HuggingFace architecture (config.json `architectures[0]`) -> vLLM
# `--tool-call-parser` id, most specific first (llama4 before llama, gemma4
# before gemma). Only tool-capable families are listed; anything else is
# chat-only.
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

# Families whose <think> blocks vLLM's `qwen3` reasoning parser reads. Other
# families that think have parsers of their own (deepseek_r1, nemotron_v3,
# ...): none is guessed for them.
_QWEN_REASONING = ("qwen3", "qwen4")


def template_markers(template: str | None) -> tuple[str, ...] | None:
    """The MARKERS a chat template contains; None when it could not be read."""
    if template is None:
        return None
    return tuple(mk for mk in MARKERS if mk in template)


def _arch_parser(architecture: str) -> str:
    a = (architecture or "").lower()
    return next((parser for prefix, parser in _ARCH_TOOL_PARSERS if a.startswith(prefix)), "")


def tool_call_parser_for(architecture: str, special_tokens: tuple[str, ...] | None = None,
                         markers: tuple[str, ...] | None = None) -> str:
    """The vLLM tool-call parser for the model, or "" (chat-only). The
    template's XML tool calls are qwen3_coder whatever the architecture; else
    the architecture's (a prefix match; a family the table does not know is
    chat-only, as before). A parser whose required tokens the
    tokenizer lacks is not chosen (vLLM would not start); unknown tokens
    (None) keep it."""
    markers = markers or ()
    if all(mk in markers for mk in _XML_TOOL_CALL):
        return "qwen3_coder"
    parser = _arch_parser(architecture)
    needs = _PARSER_REQUIRED_TOKENS.get(parser, ())
    if special_tokens is not None and any(t not in special_tokens for t in needs):
        return ""
    return parser


def reasoning_parser_for(architecture: str, markers: tuple[str, ...] | None) -> str:
    """`qwen3` for a Qwen-family model whose template thinks in <think>, else ""."""
    a = (architecture or "").lower()
    if markers and all(mk in markers for mk in _THINKING) and a.startswith(_QWEN_REASONING):
        return "qwen3"
    return ""


@dataclass(frozen=True)
class Parsers:
    tool: str
    tool_origin: str
    reasoning: str
    reasoning_origin: str


def resolve(model, recipe, args) -> Parsers:
    """The parsers to write, and where each came from (for the manifest's
    comment). --tool-call-parser none: chat-only."""
    from .render import _valid_parser_name
    markers = getattr(model, "chat_markers", None)
    card_tool, card_reasoning = getattr(args, "card_parsers", ("", ""))
    override = getattr(args, "tool_call_parser", None)
    if override is not None:
        value = override.strip()
        tool = "" if value.lower() in ("", "none") else _valid_parser_name(value, "--tool-call-parser")
        tool_origin = "set via --tool-call-parser"
    elif recipe is not None and getattr(recipe, "tool_call_parser", ""):
        tool, tool_origin = recipe.tool_call_parser, "from the model's recipe"
    elif card_tool:
        tool, tool_origin = card_tool, "from the model card (--use-card-flags)"
    else:
        tool = tool_call_parser_for(model.architecture, getattr(model, "special_tokens", None), markers)
        from_template = tool and tool != tool_call_parser_for(model.architecture, getattr(model, "special_tokens", None))
        tool_origin = "from the model's chat template" if from_template else f"auto-detected from {model.architecture}"
    if recipe is not None and getattr(recipe, "reasoning_parser", ""):
        reasoning, reasoning_origin = recipe.reasoning_parser, "from the model's recipe"
    elif card_reasoning:
        reasoning, reasoning_origin = card_reasoning, "from the model card (--use-card-flags)"
    elif recipe is not None:
        reasoning, reasoning_origin = "", ""          # the recipe sets none: none is guessed
    else:
        reasoning = reasoning_parser_for(model.architecture, markers)
        reasoning_origin = "from the model's chat template (<think>)" if reasoning else ""
    return Parsers(tool, tool_origin, reasoning, reasoning_origin)
