"""The tool-call and reasoning parsers come from the chat template's markers.

The trending-models check (2026-12-19): four fine-tunes of Qwen3.5-9B and
Qwen3.8-27B (Lumine2, SmolSwarm-9B, sabi-noema-1.5, dust-research-v1-9b) got
`hermes` from their architecture. Their chat templates write tool calls as
<tool_call><function=NAME><parameter=ARG>, the format of vLLM's qwen3_coder
parser (hermes expects JSON inside <tool_call>), and think in <think>: their
base models' recipes serve them with qwen3_coder and the qwen3 reasoning parser.
Qwen2.5 and Qwen3 templates put JSON in <tool_call>: hermes, as before.

A template with none of the markers (or one that cannot be read) leaves the
choice to the architecture, as before.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from recommend_instance import model as m
from recommend_instance import parsers

# The markers in the templates as Hugging Face served them on 2026-12-19.
QWEN35_FINETUNE = ("<tool_call>", "<function=", "<parameter=", "<think>", "</think>")
QWEN3 = ("<tool_call>", "<think>", "</think>")
QWEN25 = ("<tool_call>",)
SMOLLM2 = ()


class TestMarkers:
    def test_found_in_the_template(self):
        tpl = "{%- if tools %}<tool_call>\n<function={{ name }}>\n<parameter=x>{% endif %}<think>\n\n</think>"
        assert set(parsers.template_markers(tpl)) == set(QWEN35_FINETUNE)

    def test_an_unread_template_is_unknown(self):
        assert parsers.template_markers(None) is None
        assert parsers.template_markers("") == ()


class TestToolParser:
    @pytest.mark.parametrize("arch, markers, expected", [
        ("Qwen3_5ForConditionalGeneration", QWEN35_FINETUNE, "qwen3_coder"),
        ("Qwen3ForCausalLM", QWEN35_FINETUNE, "qwen3_coder"),
        ("Qwen3ForCausalLM", QWEN3, "hermes"),
        ("Qwen2ForCausalLM", QWEN25, "hermes"),
        ("LlamaForCausalLM", None, "llama3_json"),                 # unknown template: the architecture
        ("Qwen3ForCausalLM", SMOLLM2, "hermes"),                   # no markers: the architecture
        ("SomeNewForCausalLM", QWEN25, ""),                        # an unknown family stays chat-only, as before
        ("SomeNewForCausalLM", SMOLLM2, ""),
        ("GraniteMoeHybridForCausalLM", QWEN25, "granite"),        # a known family keeps its own parser
    ])
    def test_the_template_before_the_architecture(self, arch, markers, expected):
        assert parsers.tool_call_parser_for(arch, None, markers) == expected

    def test_a_missing_token_still_rules_out_llama3_json(self):
        assert parsers.tool_call_parser_for("LlamaForCausalLM", ("<|im_start|>",), ()) == ""


class TestReasoningParser:
    @pytest.mark.parametrize("arch, markers, expected", [
        ("Qwen3_5ForConditionalGeneration", QWEN35_FINETUNE, "qwen3"),
        ("Qwen3ForCausalLM", QWEN3, "qwen3"),
        ("Qwen2ForCausalLM", QWEN25, ""),
        ("LlamaForCausalLM", ("<think>", "</think>"), ""),         # other families' parsers differ: none guessed
        ("Qwen3ForCausalLM", None, ""),
    ])
    def test_only_a_qwen_template_that_thinks(self, arch, markers, expected):
        assert parsers.reasoning_parser_for(arch, markers) == expected


def spec(**kw) -> m.ModelSpec:
    base = dict(model_id="org/qwen35-finetune", params=9 * 10 ** 9, num_layers=32, hidden_size=4096,
                num_heads=32, num_kv_heads=8, head_dim=128, vocab_size=151936, max_position=262144,
                architecture="Qwen3_5ForConditionalGeneration", chat_markers=QWEN35_FINETUNE)
    return m.ModelSpec(**{**base, **kw})


class TestResolve:
    def test_without_a_recipe_the_template_decides_and_says_so(self):
        p = parsers.resolve(spec(), None, SimpleNamespace(tool_call_parser=None))
        assert (p.tool, p.reasoning) == ("qwen3_coder", "qwen3")
        assert "chat template" in p.tool_origin and "chat template" in p.reasoning_origin

    def test_the_recipe_wins(self):
        recipe = SimpleNamespace(tool_call_parser="hermes", reasoning_parser="deepseek_r1")
        p = parsers.resolve(spec(), recipe, SimpleNamespace(tool_call_parser=None))
        assert (p.tool, p.reasoning) == ("hermes", "deepseek_r1")

    def test_a_recipe_without_parsers_leaves_the_tool_parser_to_the_template(self):
        recipe = SimpleNamespace(tool_call_parser="", reasoning_parser="")
        p = parsers.resolve(spec(), recipe, SimpleNamespace(tool_call_parser=None))
        assert (p.tool, p.reasoning) == ("qwen3_coder", "")

    def test_the_flag_wins_and_none_turns_tools_off(self):
        assert parsers.resolve(spec(), None, SimpleNamespace(tool_call_parser="none")).tool == ""
        assert parsers.resolve(spec(), None, SimpleNamespace(tool_call_parser="hermes")).tool == "hermes"


class TestReading:
    def _hub(self, monkeypatch, tokenizer_config, jinja=None):
        def get_json(url, token):
            if url.endswith("tokenizer_config.json"):
                return tokenizer_config
            raise OSError("404")
        monkeypatch.setattr(m, "_http_get_json", get_json)
        monkeypatch.setattr(m, "_http_get_text", lambda url, token, limit: jinja)

    def test_the_template_in_the_tokenizer_config(self, monkeypatch):
        self._hub(monkeypatch, {"chat_template": "<tool_call><think></think>", "eos_token": "<|im_end|>"})
        tokens, markers = m.tokenizer_facts("org/x", None, {"tokenizer_config.json"})
        assert "<|im_end|>" in tokens and set(markers) == {"<tool_call>", "<think>", "</think>"}

    def test_named_templates_are_read_together(self, monkeypatch):
        self._hub(monkeypatch, {"chat_template": [{"name": "default", "template": "<tool_call>"},
                                                  {"name": "rag", "template": "x"}]})
        assert m.tokenizer_facts("org/x", None, set())[1] == ("<tool_call>",)

    def test_the_template_file_when_the_config_has_none(self, monkeypatch):
        self._hub(monkeypatch, {}, jinja="<tool_call>\n<function=f>\n<parameter=p>")
        _, markers = m.tokenizer_facts("org/x", None, {"chat_template.jinja"})
        assert set(markers) == {"<tool_call>", "<function=", "<parameter="}

    def test_no_template_anywhere_is_unknown(self, monkeypatch):
        self._hub(monkeypatch, {})
        assert m.tokenizer_facts("org/x", None, set())[1] is None

    def test_an_unreadable_tokenizer_is_unknown(self, monkeypatch):
        def fail(url, token):
            raise OSError("401 gated")
        monkeypatch.setattr(m, "_http_get_json", fail)
        monkeypatch.setattr(m, "_http_get_text", lambda url, token, limit: None)
        assert m.tokenizer_facts("org/x", None, set()) == (None, None)


def test_a_recipe_without_a_reasoning_parser_gets_none_from_the_template():
    """The recipe's authors chose none (review, 2026-12-19)."""
    recipe = SimpleNamespace(tool_call_parser="", reasoning_parser="")
    assert parsers.resolve(spec(), recipe, SimpleNamespace(tool_call_parser=None)).reasoning == ""


def test_the_cards_parsers_are_named_as_the_cards():
    p = parsers.resolve(spec(chat_markers=()), None, SimpleNamespace(tool_call_parser=None,
                                                                     card_parsers=("hermes", "qwen3")))
    assert (p.tool, p.reasoning) == ("hermes", "qwen3")
    assert "model card" in p.tool_origin and "model card" in p.reasoning_origin
