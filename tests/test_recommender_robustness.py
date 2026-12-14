"""new-model on unusual input: clear refusals instead of tracebacks, wrong
manifests or misleading messages (stress test of 2026-12-05, ~70 runs).
"""
from __future__ import annotations

import io
import json
import urllib.error

import pytest

from recommend_instance import catalog, cli
from recommend_instance import model as mod
from recommend_instance.model import ModelSpec

STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}


def spec(arch="Qwen2ForCausalLM", heads=28, kv=4, params=7.6e9, layers=28, hidden=3584, window=32768, mid="org/m"):
    return ModelSpec(model_id=mid, params=int(params), num_layers=layers, hidden_size=hidden, num_heads=heads,
                     num_kv_heads=kv, head_dim=128, vocab_size=150000, max_position=window, architecture=arch)


@pytest.fixture
def run(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def go(argv, model=None, fetch=None):
        calls = []
        if fetch is None:
            def fetch(mid, tok):
                calls.append(mid)
                return model or spec(mid=mid)
        monkeypatch.setattr(cli, "fetch_model", fetch)
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "eu-north-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "static catalog"))
        try:
            code = cli.main(argv)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
            out, err = capsys.readouterr()
            return code, out + err + ("" if isinstance(e.code, int) else str(e.code)), calls
        out, err = capsys.readouterr()
        return code, out + err, calls

    return go


class TestModelIds:
    @pytest.mark.parametrize("mid", ["not a/valid id!!", "a/b c", "Qwen/Qwen2.5-7B-Instruct?x=1", "../../etc/passwd"])
    def test_an_invalid_id_is_refused_before_any_request(self, run, mid):
        code, text, calls = run([mid])
        assert code != 0 and "not a Hugging Face model id" in text and calls == []

    def test_a_reply_that_is_not_json_is_a_clean_error(self, monkeypatch):
        def bad(url, token):
            raise json.JSONDecodeError("Expecting value", "<html>", 0)
        monkeypatch.setattr(mod, "_http_get_json", bad)
        with pytest.raises(SystemExit) as e:
            mod.fetch_model("org/m", None)
        assert "unexpected reply" in str(e.value)

    def test_401_without_a_token_is_not_found_or_gated(self, monkeypatch):
        def denied(url, token):
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b""))
        monkeypatch.setattr(mod, "_http_get_json", denied)
        with pytest.raises(SystemExit) as e:
            mod.fetch_model("nobody/nothing", None)
        msg = str(e.value)
        assert "not found" in msg and "gated" in msg and "HF_TOKEN" in msg


class TestBounds:
    @pytest.mark.parametrize("seq", ["0", "-5", "1", "100"])
    def test_a_context_too_short_to_serve_is_refused(self, run, seq):
        code, text, _ = run(["org/m", "--seq", seq])
        assert code != 0 and "--seq" in text and "256" in text

    @pytest.mark.parametrize("flag", ["--batch", "--limit"])
    def test_counts_must_be_positive(self, run, flag):
        code, text, _ = run(["org/m", flag, "0"])
        assert code != 0 and flag in text

    def test_an_average_context_beyond_the_window_is_refused(self, run):
        code, text, _ = run(["org/m", "--avg-context", "10000000"])
        assert code != 0 and "--avg-context" in text and "32,768" in text


class TestModelKinds:
    @pytest.mark.parametrize("arch", ["BertModel", "XLMRobertaModel", "BertForMaskedLM",
                                      "DebertaV2ForSequenceClassification"])
    def test_an_encoder_or_embedding_model_is_refused_with_why(self, run, arch):
        code, text, _ = run(["org/m"], model=spec(arch=arch))
        assert code != 0 and "embedding" in text.lower() and arch in text

    def test_a_config_without_attention_heads_names_its_architecture(self, monkeypatch):
        monkeypatch.setattr(mod, "_http_get_json", lambda url, token: {
            "architectures": ["MambaForCausalLM"], "num_hidden_layers": 64, "hidden_size": 2560})
        with pytest.raises(SystemExit) as e:
            mod.fetch_model("state-spaces/mamba-2.8b-hf", None)
        assert "MambaForCausalLM" in str(e.value) and "attention" in str(e.value)


class TestInstanceTypes:
    def test_a_non_gpu_type_is_called_that(self, run, monkeypatch):
        monkeypatch.setattr(cli, "resolve_offerings", lambda *_: frozenset({"c5.large", "g6.xlarge"}))
        code, text, _ = run(["org/m", "--instance-type", "c5.large"])
        assert code != 0 and "not a GPU instance" in text and "not offered" not in text

    def test_host_memory_is_named_when_it_is_the_limit(self, run):
        # Qwen2.5-7B fits g6.xlarge's 24 GB GPU, not its 16 GiB of host memory
        code, text, _ = run(["org/m", "--instance-type", "g6.xlarge"])
        assert code != 0 and "host memory" in text and "16 GiB" in text

    def test_a_tensor_parallel_degree_that_does_not_divide_the_heads(self, run):
        code, text, _ = run(["org/m", "--tp", "8"])
        assert code != 0 and "--tp 8" in text and "28 attention heads" in text and "several nodes" not in text


class TestTargets:
    def test_an_unreachable_target_says_so(self, run):
        code, text, _ = run(["org/m", "--target-tok-s", "1000"])
        assert code == 0 and "1,000 tok/s" in text and "no option" in text.lower()


class TestExtraArgs:
    def test_a_flag_with_its_value_in_one_string_is_split(self):
        from recommend_instance.render import _expand_extra_args
        assert _expand_extra_args(["--max-num-seqs 64"]) == ["--max-num-seqs", "64"]
        assert _expand_extra_args(['--speculative-config {"a": 1}']) == ["--speculative-config", '{"a": 1}']

    @pytest.mark.parametrize("flag,field", [("--max-model-len 4096", "--seq"),
                                            ("--tensor-parallel-size 2", "--tp"),
                                            ("--tool-call-parser hermes", "--tool-call-parser")])
    def test_a_flag_the_manifest_sets_points_to_its_option(self, run, flag, field):
        code, text, _ = run(["org/m", "--extra-arg", flag])
        assert code != 0 and field in text
