"""A checkpoint in Mistral's own format reaches vLLM with the flags that read it.

vLLM looks for config.json unless told otherwise: a params.json-only repo
needs --config-format mistral --tokenizer-mode mistral --load-format mistral
(the model cards' `vllm serve` lines). With weights streamed from the model
cache the platform sets --load-format runai_streamer itself (the RGDs), which
reads the consolidated files too. A recipe's or the user's own value wins.

NemoChonk (Mistral 5, 2026-12-17): no published vLLM image serves it; its card
installs vLLM from Mistral's fork. new-model sizes it and says so, and deploys
it only from an image the operator names.
"""
from __future__ import annotations

import re

import pytest
import yaml

from recommend_instance import catalog, cli, mistral_params
from recommend_instance import model as mod
from new_model_output import manifest_text
from test_mistral_params import FLASH, LARGE3, NANO, _repo

STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}
FORK_IMAGE = "registry.example.com/team/vllm-nemochonk:preview"


@pytest.fixture
def new_model(monkeypatch, capsys):
    """Run `new-model` for a Mistral-format repo: (exit code, stdout, stderr)."""
    monkeypatch.setenv("NO_COLOR", "1")

    def run(model_id, *argv, streaming=False):
        _repo(monkeypatch, model_id)
        spec = mod.fetch_model(model_id, None)
        capsys.readouterr()
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _token: spec)
        monkeypatch.setattr(cli, "detect_region", lambda explicit: explicit or "us-east-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda _r, _f, _v: (dict(STATIC_PRICES), "static catalog"))
        monkeypatch.setattr(cli, "_cache_decision", lambda _m, _v, _a: (streaming, ""))
        try:
            code = cli.main([model_id, *argv, "--show-manifest"])
        except SystemExit as e:
            out, err = capsys.readouterr()
            return (e.code, out, err) if isinstance(e.code, int) else (1, out, err + str(e.code))
        out, err = capsys.readouterr()
        return code, out, err

    return run


def _extra_args(out: str) -> list[str]:
    return yaml.safe_load(manifest_text(out))["spec"].get("extraArgs") or []


def _pairs(args: list[str]) -> dict[str, str]:
    return {a: b for a, b in zip(args, args[1:]) if a.startswith("--") and not b.startswith("--")}


class TestServeFlags:
    def test_all_three_by_default(self):
        assert mistral_params.serve_flags(set(), streaming=False) == list(mistral_params.SERVE_FLAGS)

    def test_streaming_leaves_the_load_format_to_the_platform(self):
        assert "--load-format" not in mistral_params.serve_flags(set(), streaming=True)

    def test_a_flag_already_given_is_not_given_twice(self):
        flags = mistral_params.serve_flags({"--tokenizer-mode", "--load-format"}, streaming=False)
        assert flags == ["--config-format", "mistral"]


class TestManifest:
    def test_a_mistral_format_model_is_served_with_the_mistral_flags(self, new_model):
        code, out, err = new_model(LARGE3)
        assert code == 0, err
        assert _pairs(_extra_args(out)) == {"--config-format": "mistral", "--tokenizer-mode": "mistral",
                                            "--load-format": "mistral"}

    def test_streamed_weights_keep_the_platforms_load_format(self, new_model):
        code, out, err = new_model(LARGE3, streaming=True)
        assert code == 0, err
        pairs = _pairs(_extra_args(out))
        assert "--load-format" not in pairs and pairs["--config-format"] == "mistral"

    def test_the_users_own_value_wins(self, new_model):
        code, out, err = new_model(LARGE3, "--extra-arg=--tokenizer-mode=auto")
        assert code == 0, err
        args = _extra_args(out)
        assert "--tokenizer-mode=auto" in args and "--tokenizer-mode" not in args


class TestNemoChonk:
    @pytest.mark.parametrize("model_id", [FLASH, NANO])
    def test_it_is_sized_and_the_missing_image_is_named(self, new_model, model_id):
        code, out, err = new_model(model_id)
        assert code == 0, err
        assert "Recommendation" in out
        text = re.sub(r"\s+", " ", out + err)
        assert "no published vLLM image serves it" in text and "Mistral5-NemoChonk-Preview" in text

    def test_it_is_not_deployed_on_an_image_that_cannot_load_it(self, new_model):
        code, out, err = new_model(FLASH, "--deploy")
        assert code == 1
        assert "--vllm-image" in err and "Mistral5-NemoChonk-Preview" in err

    def test_an_image_the_operator_names_is_used(self, new_model):
        code, out, err = new_model(FLASH, "--vllm-image", FORK_IMAGE)
        assert code == 0, err
        assert "no published vLLM image" not in re.sub(r"\s+", " ", out + err)
        spec = yaml.safe_load(manifest_text(out))["spec"]
        assert spec["image"] == FORK_IMAGE
        assert _pairs(spec["extraArgs"])["--config-format"] == "mistral"


def test_a_recipes_underscore_spelling_counts_as_given():
    """Mistral-Large-3's recipe writes --tokenizer_mode; vLLM reads both spellings."""
    taken = {"--tokenizer_mode", "--config_format", "--load_format"}
    assert mistral_params.serve_flags(taken, streaming=False) == []
