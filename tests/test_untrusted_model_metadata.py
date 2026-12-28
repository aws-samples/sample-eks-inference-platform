"""What a model repo says about itself is external data: a value new-model
cannot use stops it with a message or is ignored, and never changes the
manifest's fields or ends in a traceback."""
from __future__ import annotations

import http.client

import pytest

from recommend_instance import checkpoint, model


@pytest.mark.parametrize("names", [["Qwen3ForCausalLM\n  replicas: 9"], ["Qwen3ForCausalLM\n"], ["a b"], ["x" * 200],
                                   [3], "Qwen3ForCausalLM", {"a": 1}])
def test_an_architecture_that_is_not_a_class_name_is_refused(names):
    with pytest.raises(SystemExit) as e:
        model._architecture("org/m", {"architectures": names})
    assert "not a valid name" in str(e.value) and "\n" not in str(e.value)


def test_architectures_as_models_write_them():
    assert model._architecture("org/m", {"architectures": ["Qwen3_5MoeForCausalLM"]}) == "Qwen3_5MoeForCausalLM"
    assert model._architecture("org/m", {}) == model._architecture("org/m", {"architectures": []}) == ""


@pytest.mark.parametrize("nested", [False, True])
def test_fetch_model_refuses_it(monkeypatch, nested):
    bad = {"architectures": ["Qwen3ForCausalLM\n  replicas: 9"]}
    cfg = {"architectures": ["Qwen3ForCausalLM"], "text_config": bad} if nested else bad
    monkeypatch.setattr(model, "_http_get_json", lambda *a, **k: cfg)
    with pytest.raises(SystemExit, match="not a valid name"):
        model.fetch_model("org/m", None)


@pytest.mark.parametrize("error", [http.client.IncompleteRead(b""), http.client.InvalidURL("x")])
def test_a_broken_read_of_the_headers_sizes_from_the_config(monkeypatch, error):
    def fail(*_a, **_k):
        raise error
    monkeypatch.setattr(checkpoint, "_get", fail)
    assert checkpoint.read_checkpoint("org/m", ["model.safetensors"], None, None) is None


def test_a_deeply_nested_header_is_a_header_error():
    with pytest.raises(checkpoint.HeaderError):
        checkpoint.parse_header(b"[" * 200_000)
