"""A model that does not write text is refused for what it is.

The trending-models check (2026-12-19): ACE-Music-V1-Flash (text-to-audio)
was refused because "state-space models such as Mamba are not supported";
Ideogram-4.6-dev (image-to-image, gated) as "not found, or gated";
NVIDIA-Nemotron-3.5-Decision (NemotronForDecision, which answers on an
endpoint of its own) as a model newer than the platform's vLLM. An embedding
model on a CausalLM architecture (Hugging Face task feature-extraction) would
have been sized as a chat model.
"""
# ruff: noqa: F811  (new_model is a fixture imported from test_recipe_gpu_types)
from __future__ import annotations

import io
import urllib.error

import pytest

from recommend_instance import model as m
from recommend_instance import tasks
from recommend_instance.model import ModelSpec
from test_recipe_gpu_types import new_model  # noqa: F401


class TestWhatItIs:
    @pytest.mark.parametrize("task, arch, what", [
        ("text-to-audio", "", "an audio-generation model"),
        ("image-to-image", "", "an image-generation model"),
        ("feature-extraction", "BertModel", "an embedding model"),
        ("", "NemotronForDecision", "a decision model, which answers on an endpoint of its own"),
    ])
    def test_named(self, task, arch, what):
        assert tasks.what_it_is(task, arch) == what

    @pytest.mark.parametrize("task", ["text-generation", "image-text-to-text", "any-to-any", "", "a-new-task"])
    def test_what_may_write_text_is_not_refused(self, task):
        assert tasks.refusal("org/m", task, "LlamaForCausalLM") == ""

    def test_the_message(self):
        msg = tasks.refusal("ACE-Music/ACE-Music-V1-Flash", "text-to-audio")
        assert msg.startswith("error: ACE-Music/ACE-Music-V1-Flash is an audio-generation model "
                              "(Hugging Face task: text-to-audio).")
        assert "chat and completions API" in msg


def _hub(monkeypatch, *, config=None, config_error=None, info=None):
    def get(url, token):
        if url.endswith("/config.json"):
            if config_error:
                raise urllib.error.HTTPError(url, config_error, "x", {}, io.BytesIO(b""))
            return config
        if "/api/models/" in url:
            return info
        raise OSError("404")
    monkeypatch.setattr(m, "_http_get_json", get)


class TestFetch:
    def test_an_audio_model_without_attention(self, monkeypatch):
        _hub(monkeypatch, config={"model_type": "ace"}, info={"pipeline_tag": "text-to-audio"})
        with pytest.raises(SystemExit) as e:
            m.fetch_model("ACE-Music/ACE-Music-V1-Flash", None)
        assert "is an audio-generation model (Hugging Face task: text-to-audio)" in str(e.value)

    def test_a_gated_image_model(self, monkeypatch):
        _hub(monkeypatch, config_error=401, info={"pipeline_tag": "image-to-image", "gated": "auto"})
        with pytest.raises(SystemExit) as e:
            m.fetch_model("ideogram-ai/Ideogram-4.6-dev", None)
        assert "is an image-generation model" in str(e.value)

    def test_a_gated_text_model_still_says_gated(self, monkeypatch):
        _hub(monkeypatch, config_error=401, info={"pipeline_tag": "text-generation", "gated": "auto"})
        with pytest.raises(SystemExit) as e:
            m.fetch_model("meta-llama/Llama-3.1-8B-Instruct", None)
        assert "gated" in str(e.value)

    def test_a_repo_without_config(self, monkeypatch):
        _hub(monkeypatch, config_error=404, info={"pipeline_tag": "text-to-image",
                                                  "siblings": [{"rfilename": "model_index.json"}]})
        with pytest.raises(SystemExit) as e:
            m.fetch_model("org/diffusion", None)
        assert "is an image-generation model" in str(e.value)


def test_a_causal_lm_with_another_task_is_a_warning_not_a_refusal(new_model):
    """The task is the author's label: chat fine-tunes carry question-answering
    or text-classification tags (review, 2026-12-19). The architecture decides."""
    spec = ModelSpec(model_id="Qwen/Qwen3-Embedding-8B", params=int(8e9), num_layers=36, hidden_size=4096,
                     num_heads=32, num_kv_heads=8, head_dim=128, vocab_size=151665, max_position=32768,
                     architecture="Qwen3ForCausalLM", pipeline_tag="feature-extraction")
    code, out, err = new_model([], spec)
    assert code == 0, out + err
    text = " ".join(w for w in out.split() if w != "│")
    assert "Hugging Face lists Qwen/Qwen3-Embedding-8B as an embedding model (task: feature-extraction)" in text


def test_new_model_refuses_a_decision_model(new_model):
    spec = ModelSpec(model_id="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4", params=int(8.5e9), num_layers=34,
                     hidden_size=4096, num_heads=32, num_kv_heads=8, head_dim=128, vocab_size=131072,
                     max_position=131073, architecture="NemotronForDecision")
    code, out, err = new_model([], spec)
    assert code != 0 and "is a decision model, which answers on an endpoint of its own" in out + err
