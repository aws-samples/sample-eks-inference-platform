"""The model card's `vllm serve` command and image, as suggestions.

A model without a recipe on recipes.vllm.ai often says on its card how to
serve it (the trending-models check, 2026-12-19: Matilda-Quokka, ZAYA1.5,
Nanbeige4.3 and others). The card is external text anyone can write, so:

- what it says is shown, and used only with --use-card-flags;
- only flags a vLLM build accepts are kept, without the ones the platform sets
  itself and the ones that load other code or files (plugins, worker classes,
  paths); --trust-remote-code never comes from the card: the operator adds it;
- only a vLLM project image (vllm/... on Docker Hub) is named, and only as a
  suggestion (the stop message for a model the platform's vLLM cannot serve);
- with a recipe, the card is only a cross-check: what it passes beyond the recipe.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from recommend_instance import card

MODEL = "Maincode/Matilda-Quokka-1-40B"
README = """---
license: apache-2.0
---
# Matilda

## Serving with vLLM

```bash
vllm serve Maincode/Matilda-Quokka-1-40B \\
    --tensor-parallel-size 2 \\
    --max-model-len 131072 \\
    --enable-chunked-prefill \\
    --trust-remote-code \\
    --kv-cache-dtype fp8 \\
    --worker-extension-cls evil.Ext \\
    --chat-template /tmp/x.jinja \\
    --port 8000
```

Or with Docker:

```bash
docker run --gpus all -p 8000:8000 vllm/vllm-openai:v0.35.0 --model Maincode/Matilda-Quokka-1-40B
```
"""
KNOWN = frozenset({"--tensor-parallel-size", "--max-model-len", "--enable-chunked-prefill", "--trust-remote-code",
                   "--kv-cache-dtype", "--worker-extension-cls", "--chat-template", "--port", "--model",
                   "--speculative-config", "--enable-prefix-caching", "--max-num-seqs", "--revision",
                   "--hf-overrides", "--max-num-batched-tokens"})


@pytest.fixture(autouse=True)
def known(monkeypatch):
    monkeypatch.setattr(card, "known_flags", lambda: KNOWN)


class TestParse:
    def test_only_scheduling_and_caching_flags(self):
        s = card.parse(README, MODEL)
        assert s.flags == ("--enable-chunked-prefill",)

    def test_remote_code_is_noticed_not_taken(self):
        assert card.parse(README, MODEL).trust_remote_code

    def test_what_is_left_out_is_said(self):
        s = card.parse(README, MODEL)
        assert set(s.refused) == {"--kv-cache-dtype", "--worker-extension-cls", "--chat-template"}

    def test_a_vllm_image_is_suggested(self):
        assert card.parse(README, MODEL).image == "vllm/vllm-openai:v0.35.0"

    @pytest.mark.parametrize("text", [
        "```\nvllm serve other/model --enable-chunked-prefill\n```",            # another model's command
        "vllm serve Maincode/Matilda-Quokka-1-40B --enable-chunked-prefill",    # not in a code block
        "```\necho vllm serve Maincode/Matilda-Quokka-1-40B\n```",
        ""])
    def test_nothing_from_text_that_is_not_its_command(self, text):
        s = card.parse(text, MODEL)
        assert s.flags == () and not s.trust_remote_code

    def test_an_image_from_elsewhere_is_not_suggested(self):
        text = "```\ndocker run ghcr.io/someone/vllm:latest --model Maincode/Matilda-Quokka-1-40B\n```"
        assert card.parse(text, MODEL).image == ""

    def test_unknown_flags_and_control_characters_are_dropped(self):
        text = ("```\nvllm serve Maincode/Matilda-Quokka-1-40B --made-up-flag 3 --kv-cache-dtype 'fp8\x1b[2J'"
                " --enable-prefix-caching\n```")
        s = card.parse(text, MODEL)
        assert s.flags == ("--enable-prefix-caching",)

    def test_the_id_matches_without_case(self):
        text = "```\nvllm serve maincode/matilda-quokka-1-40b --enable-prefix-caching\n```"
        assert card.parse(text, MODEL).flags == ("--enable-prefix-caching",)

    def test_a_json_value_is_kept_whole(self):
        text = ("```\nvllm serve Maincode/Matilda-Quokka-1-40B --speculative-config "
                "'{\"method\": \"mtp\", \"num_speculative_tokens\": 2}'\n```")
        assert card.parse(text, MODEL).flags == ("--speculative-config", '{"method": "mtp", "num_speculative_tokens": 2}')

    def test_an_unbalanced_quote_is_no_command(self):
        text = "```\nvllm serve Maincode/Matilda-Quokka-1-40B --kv-cache-dtype 'fp8\n```"
        assert card.parse(text, MODEL).flags == ()


class TestNotes:
    def test_without_a_recipe_how_to_use_them(self):
        note = card.note(card.parse(README, MODEL), None, applied=False)
        assert "serves it with --enable-chunked-prefill: not applied" in note and "--use-card-flags" in note
        assert "--extra-arg --trust-remote-code" in note
        assert "--worker-extension-cls" in note

    def test_applied(self):
        note = card.note(card.parse(README, MODEL), None, applied=True)
        assert "added to extraArgs (--use-card-flags)" in note

    def test_with_a_recipe_only_what_it_adds(self):
        recipe = SimpleNamespace(extra_args=("--kv-cache-dtype", "fp8"), layouts={})
        note = card.note(card.parse(README, MODEL), recipe, applied=False)
        assert "--enable-chunked-prefill" in note and "kv-cache-dtype" not in note and "recipe" in note

    def test_with_a_recipe_that_has_them_all_nothing(self):
        recipe = SimpleNamespace(extra_args=("--kv-cache-dtype", "fp8", "--enable-chunked-prefill"), layouts={})
        s = card.parse(README, MODEL)
        assert card.note(card.Suggestion(flags=s.flags), recipe, applied=False) == ""

    def test_nothing_to_say(self):
        assert card.note(card.Suggestion(), None, applied=False) == ""


class TestRead:
    def test_the_readme_is_read_capped(self, monkeypatch):
        seen = {}

        def get(url, token, limit):
            seen["url"], seen["limit"] = url, limit
            return README
        monkeypatch.setattr(card, "_http_get_text", get)
        assert card.read(MODEL, None).flags
        assert seen["url"].endswith(f"{MODEL}/resolve/main/README.md") and seen["limit"] == card.MAX_CARD_BYTES

    def test_an_unreadable_card_is_no_suggestion(self, monkeypatch):
        monkeypatch.setattr(card, "_http_get_text", lambda url, token, limit: None)
        assert card.read(MODEL, None) == card.Suggestion()


# ruff: noqa: F811  (new_model is a fixture imported from test_recipe_gpu_types)
from test_recipe_gpu_types import llama, new_model  # noqa: E402,F401
from new_model_output import manifest as _manifest  # noqa: E402


class TestNewModel:
    @pytest.fixture
    def card_says(self, monkeypatch):
        def say(text):
            monkeypatch.setattr(card, "read", lambda model_id, token: card.parse(text, model_id))
        return say

    CMD = "```\nvllm serve org/llama --enable-chunked-prefill --max-num-seqs 64 --trust-remote-code\n```"

    def test_shown_not_applied(self, new_model, card_says):
        card_says(self.CMD)
        code, out, err = new_model([], llama())
        assert code == 0, out + err
        text = " ".join(w for w in out.split() if w != "│")
        assert "The model card serves it with --enable-chunked-prefill --max-num-seqs 64: not applied" in text
        assert "--enable-chunked-prefill" not in (_manifest(out)["spec"].get("extraArgs") or [])

    def test_applied_with_the_flag_but_never_remote_code(self, new_model, card_says):
        card_says(self.CMD)
        code, out, err = new_model(["--use-card-flags"], llama())
        assert code == 0, out + err
        extra = _manifest(out)["spec"]["extraArgs"]
        assert extra[-3:] == ["--enable-chunked-prefill", "--max-num-seqs", "64"]
        assert "--trust-remote-code" not in extra

    def test_the_operators_own_flags_win(self, new_model, card_says):
        card_says(self.CMD)
        code, out, err = new_model(["--use-card-flags", "--extra-arg", '["--max-num-seqs", "8"]'], llama())
        assert code == 0, out + err
        extra = _manifest(out)["spec"]["extraArgs"]
        assert extra.count("--max-num-seqs") == 1 and extra[extra.index("--max-num-seqs") + 1] == "8"
        assert extra.index("--enable-chunked-prefill") < extra.index("--max-num-seqs")

    def test_the_stop_message_names_the_cards_image(self, new_model, card_says, monkeypatch):
        from recommend_instance import vllm_support
        monkeypatch.setattr(vllm_support, "supported_architectures", lambda tag: frozenset({"OtherForCausalLM"}))
        card_says("```\ndocker run --gpus all vllm/vllm-openai:llama-day0 --model org/llama\n```")
        code, out, err = new_model([], llama())
        assert code != 0
        assert "--vllm-image vllm/vllm-openai:llama-day0 (read from the card: check it)" in out + err


class TestCardShapes:
    def test_a_docker_run_with_the_model_after_the_image(self):
        text = ("```bash\ndocker run --gpus all -p 8000:8000 \\\n  vllm/vllm-openai:zaya Zyphra/ZAYA1.5-8B-Diffusion \\\n"
                "  --speculative-config '{\"method\": \"single_forward\"}' \\\n"
                "  --enable-auto-tool-choice --tool-call-parser zaya --reasoning-parser zaya\n```")
        s = card.parse(text, "Zyphra/ZAYA1.5-8B-Diffusion")
        assert s.image == "vllm/vllm-openai:zaya"
        assert s.flags == ("--speculative-config", '{"method": "single_forward"}')
        assert (s.tool_parser, s.reasoning_parser) == ("zaya", "zaya")

    def test_a_variable_set_in_the_block(self):
        text = ("```bash\nMODEL_PATH=Nanbeige/Nanbeige4.3-3B\nvllm serve ${MODEL_PATH} \\\n    --host 0.0.0.0 \\\n"
                "    --gpu-memory-utilization 0.8 --enable-auto-tool-choice --reasoning-parser qwen3\n```")
        s = card.parse(text, "Nanbeige/Nanbeige4.3-3B")
        assert s.reasoning_parser == "qwen3" and s.flags == ()

    def test_a_parser_name_that_is_not_a_name_is_dropped(self):
        text = "```\nvllm serve org/m --tool-call-parser 'a b;rm' --reasoning-parser qwen3\n```"
        s = card.parse(text, "org/m")
        assert (s.tool_parser, s.reasoning_parser) == ("", "qwen3")


def test_the_cards_parsers_with_the_flag(new_model, monkeypatch):
    text = "```\nvllm serve org/llama --tool-call-parser llama3_json --reasoning-parser deepseek_r1\n```"
    monkeypatch.setattr(card, "read", lambda model_id, token: card.parse(text, model_id))
    code, out, err = new_model(["--use-card-flags"], llama())
    assert code == 0, out + err
    spec = _manifest(out)["spec"]
    assert spec["toolCallParser"] == "llama3_json" and spec["reasoningParser"] == "deepseek_r1"
    assert "from the model card" in out


class TestReviewFindings:
    """The 2026-12-19 review: what a card must not reach."""

    @pytest.mark.parametrize("args", [
        "--revision $(HF_TOKEN)",                                         # Kubernetes would expand it
        "--max-num-seqs $(HF_TOKEN)",
        "--hf-overrides '{\"max_position_embeddings\": 9}'",            # sizing
        "--speculative-config '{\"method\": \"eagle3\", \"model\": \"someone/draft\"}'",   # another repo's weights
        "--kv-cache-dtype fp8",
    ])
    def test_left_out(self, args):
        s = card.parse(f"```\nvllm serve org/m {args}\n```", "org/m")
        assert s.flags == () and s.refused

    def test_a_short_flag_is_not_carried_as_a_value(self):
        s = card.parse("```\nvllm serve org/m --enable-prefix-caching -tp 1 -dp 4\n```", "org/m")
        assert s.flags == () and s.refused == ("--enable-prefix-caching",)

    def test_a_self_drafting_config_is_taken(self):
        s = card.parse("```\nvllm serve org/m --speculative-config '{\"method\": \"mtp\"}'\n```", "org/m")
        assert s.flags == ("--speculative-config", '{"method": "mtp"}')

    def test_the_equals_form(self):
        s = card.parse("```\nvllm serve org/m --max-num-seqs=32\n```", "org/m")
        assert s.flags == ("--max-num-seqs", "32")
