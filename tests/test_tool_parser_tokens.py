"""A tool-call parser is written only when the model's tokenizer has its tokens.

new-model picks the parser from the architecture, and LlamaForCausalLM maps to
vLLM's llama3_json. Many Llama-architecture models do not use Llama 3's
tokenizer (SmolLM2, TinyLlama, ...). vLLM v0.33.0's Llama3JsonToolParser raises
at startup when the tokenizer has no '<|python_tag|>', so the container exits on
every start: the E2E model HuggingFaceTB/SmolLM2-360M-Instruct (ChatML tokens,
no <|python_tag|>) crash-looped in every run of 2026-12-09/10.

Of the parsers new-model writes, only llama3_json refuses to start without its
token (hermes, mistral, granite, gemma4, llama4_pythonic do not, checked in
vLLM v0.33.0). A tokenizer that cannot be read is "unknown", not "missing": the
parser stays, so a gated Llama 3 read without a token keeps tool calling.
"""
from __future__ import annotations

import json

from recommend_instance import model as m
from recommend_instance.render import tool_call_parser_for

SMOLLM2 = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<repo_name>")
LLAMA31 = ("<|begin_of_text|>", "<|end_of_text|>", "<|python_tag|>", "<|eot_id|>")


def test_a_llama_architecture_without_the_llama3_tool_token_is_chat_only():
    assert tool_call_parser_for("LlamaForCausalLM", SMOLLM2) == ""


def test_a_llama3_tokenizer_keeps_its_parser():
    assert tool_call_parser_for("LlamaForCausalLM", LLAMA31) == "llama3_json"


def test_an_unknown_tokenizer_keeps_the_parser():
    assert tool_call_parser_for("LlamaForCausalLM", None) == "llama3_json"
    assert tool_call_parser_for("LlamaForCausalLM") == "llama3_json"


def test_parsers_that_start_without_their_tokens_are_unaffected():
    assert tool_call_parser_for("Qwen3ForCausalLM", SMOLLM2) == "hermes"


def test_special_tokens_are_read_from_tokenizer_config(monkeypatch):
    cfg = {"added_tokens_decoder": {"0": {"content": "<|endoftext|>"}, "1": {"content": "<|im_start|>"}},
           "bos_token": "<|im_start|>", "eos_token": {"content": "<|im_end|>"}}
    monkeypatch.setattr(m, "_http_get_json", lambda url, token: cfg if url.endswith("tokenizer_config.json") else {})
    assert set(m.special_tokens("HuggingFaceTB/SmolLM2-360M-Instruct", None)) == {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>"}


def test_special_tokens_are_unknown_when_the_tokenizer_cannot_be_read(monkeypatch):
    def fail(url, token):
        raise OSError("401 gated")
    monkeypatch.setattr(m, "_http_get_json", fail)
    assert m.special_tokens("meta-llama/Llama-3.1-8B-Instruct", None) is None


def test_the_spec_carries_its_special_tokens():
    spec = m.ModelSpec(**{**json.loads(json.dumps({})), "model_id": "x/y", "params": 1, "num_layers": 1,
                          "hidden_size": 1, "num_heads": 1, "num_kv_heads": 1, "head_dim": 1, "vocab_size": 1,
                          "max_position": 1, "architecture": "LlamaForCausalLM", "special_tokens": SMOLLM2})
    assert spec.special_tokens == SMOLLM2
