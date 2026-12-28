"""A fine-tune without a recipe of its own uses its base model's.

The trending-models check (2026-12-19): fine-tunes and re-releases of models
recipes.vllm.ai covers (Qwen3.5-9B, Qwen3.8-27B, Qwen4-35B-A3B, Kimi-K3.1-Pro,
DeepSeek-V4.1-Flash) got no recipe, because the site is looked up by exact
model id: no image for an architecture the platform's vLLM does not have yet,
no parsers, none of the flags the base model needs.

The base model is the model card's `base_model` (external data): one model, a
valid id, not an adapter or a merge, and the same architecture and shape (layers,
hidden size, heads), read from the base model's own config.json. What is
inherited is said in the output. Not inherited: --trust-remote-code (the code
is the fine-tune's own repo, not the base model's: the operator adds it) and
the speculative decoding (its acceptance was measured on the base model).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from recommend_instance import model as m
from recommend_instance import recipes, vllm_recipes

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "vllm_recipes"
BASE = "Qwen/Qwen4-35B-A3B"
TUNE = "ukisai/Swift-Qwen4-35B-A3B"
CONFIG = {"architectures": ["Qwen4MoeForConditionalGeneration"], "num_hidden_layers": 40, "hidden_size": 2048,
          "num_attention_heads": 32, "num_key_value_heads": 4}


def _qwen4_doc() -> dict:
    return json.loads((FIXTURES / "Qwen__Qwen4-35B-A3B.json").read_text(encoding="utf-8"))


@pytest.fixture
def site(monkeypatch):
    """The site has the base model's recipe only."""
    seen: list[str] = []

    def fetch(url):
        seen.append(url)
        return _qwen4_doc() if url == f"{vllm_recipes.SITE}/{BASE}.json" else None
    monkeypatch.setattr(vllm_recipes, "_fetch", fetch)
    vllm_recipes.clear_cache()
    return seen


class TestTheBaseModel:
    def _hub(self, monkeypatch, base_config=CONFIG):
        def get(url, token):
            if url == m.HF_RAW_CONFIG.format(BASE):
                if base_config is None:
                    raise OSError("404")
                return base_config
            raise OSError(f"unexpected {url}")
        monkeypatch.setattr(m, "_http_get_json", get)

    @pytest.mark.parametrize("card", [{"base_model": BASE}, {"base_model": [BASE]},
                                      {"base_model": BASE, "base_model_relation": "finetune"},
                                      {"base_model": BASE, "base_model_relation": "quantized"}])
    def test_one_base_with_the_same_architecture_and_shape(self, monkeypatch, card):
        self._hub(monkeypatch)
        assert m.recipe_base(TUNE, {"cardData": card}, CONFIG, None) == BASE

    @pytest.mark.parametrize("card", [
        {}, {"base_model": [BASE, "other/model"]}, {"base_model": TUNE}, {"base_model": "not a model id"},
        {"base_model": BASE, "base_model_relation": "adapter"}, {"base_model": BASE, "base_model_relation": "merge"},
        {"base_model": 7}])
    def test_none_from_a_card_that_does_not_name_one(self, monkeypatch, card):
        self._hub(monkeypatch)
        assert m.recipe_base(TUNE, {"cardData": card}, CONFIG, None) == ""

    @pytest.mark.parametrize("change", [{"architectures": ["Qwen3ForCausalLM"]}, {"num_hidden_layers": 24},
                                        {"hidden_size": 4096}, {"num_key_value_heads": 8}])
    def test_none_when_the_base_model_differs(self, monkeypatch, change):
        self._hub(monkeypatch, {**CONFIG, **change})
        assert m.recipe_base(TUNE, {"cardData": {"base_model": BASE}}, CONFIG, None) == ""

    def test_none_when_the_base_config_cannot_be_read(self, monkeypatch):
        self._hub(monkeypatch, None)
        assert m.recipe_base(TUNE, {"cardData": {"base_model": BASE}}, CONFIG, None) == ""

    def test_a_nested_text_config_is_compared(self, monkeypatch):
        nested = {"architectures": CONFIG["architectures"], "text_config": {k: v for k, v in CONFIG.items()
                                                                            if k != "architectures"}}
        self._hub(monkeypatch, nested)
        assert m.recipe_base(TUNE, {"cardData": {"base_model": BASE}}, CONFIG, None) == BASE


class TestInherited:
    def test_the_base_models_recipe_and_where_it_came_from(self, site):
        vllm_recipes.register_base(TUNE, BASE)
        r = recipes.recipe_for(CONFIG["architectures"][0], TUNE)
        assert r is not None and r.image == "vllm/vllm-openai:qwen4" and r.tool_call_parser == "qwen4"
        assert r.source == f"{vllm_recipes.SITE}/{BASE} (base model of {TUNE})"
        assert any(f"{BASE}'s recipe" in w and "base_model" in w for w in r.warnings)
        assert site[0] == f"{vllm_recipes.SITE}/{TUNE}.json"              # its own first
        assert all(u.startswith(f"{vllm_recipes.SITE}/{BASE}") for u in site[1:])

    def test_not_its_remote_code_nor_speculative_decoding(self, site):
        vllm_recipes.register_base(TUNE, BASE)
        r = recipes.recipe_for(CONFIG["architectures"][0], TUNE)
        own = vllm_recipes.from_json(_qwen4_doc(), BASE)
        assert "--trust-remote-code" in own.extra_args and own.speculative
        assert "--trust-remote-code" not in r.extra_args and not r.speculative
        assert any("--trust-remote-code" in w for w in r.warnings)
        for lay in r.layouts.values():
            assert "--trust-remote-code" not in lay.extra_args and "--speculative-config" not in lay.extra_args

    def test_its_own_recipe_first(self, monkeypatch):
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: _qwen4_doc() if url.endswith(f"{TUNE}.json") else None)
        vllm_recipes.clear_cache()
        vllm_recipes.register_base(TUNE, "other/base")
        r = recipes.recipe_for(CONFIG["architectures"][0], TUNE)
        assert r is not None and not any("base_model" in w for w in r.warnings)

    def test_without_a_base_nothing(self, site):
        assert recipes.recipe_for(CONFIG["architectures"][0], TUNE) is None


def test_the_output_names_the_base_models_recipe(site):
    from recommend_instance.summary_parts import recipe_words
    vllm_recipes.register_base(TUNE, BASE)
    r = recipes.recipe_for(CONFIG["architectures"][0], TUNE)
    assert recipe_words(r, TUNE) == "Qwen4-35B-A3B's recipe"


class TestReviewFindings:
    """The 2026-12-19 review."""

    @pytest.mark.parametrize("change", [{"vocab_size": 999}, {"intermediate_size": 1}, {"num_experts": 64}])
    def test_none_when_the_vocabulary_or_the_experts_differ(self, monkeypatch, change):
        base = {**CONFIG, "vocab_size": 151936, "intermediate_size": 8192, "num_experts": 128, "num_experts_per_tok": 8}
        monkeypatch.setattr(m, "_http_get_json", lambda url, token: {**base, **change})
        assert m.recipe_base(TUNE, {"cardData": {"base_model": BASE}}, base, None) == ""

    def test_the_equals_form_and_quantization_are_not_inherited(self):
        tokens = ("--trust-remote-code=true", "--speculative-config={}", "--quantization", "fp8", "--enable-prefix-caching")
        assert vllm_recipes._without_inherited(tokens) == ("--enable-prefix-caching",)
