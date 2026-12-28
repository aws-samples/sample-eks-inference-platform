"""A Hugging Face repo without config.json: new-model says what the repo is.

mistralai/NemoChonk-Flash-422B-A24B-Preview (2026-12-18) is Mistral's original
checkpoint in Mistral's own format (params.json, consolidated-*.safetensors,
tekken.json). new-model called it "a converted artifact" and told the user to
point at the source model, which it already was. It now reads that format
(test_mistral_params.py); the other formats below it cannot size.
"""
from __future__ import annotations

import io
import urllib.error

import pytest

from recommend_instance import model as mod

def _repo(monkeypatch, files: list[str] | None):
    """config.json answers 404; the repo's API answers with `files` (None: no such repo)."""
    def get(url, token):
        if url.endswith("/config.json"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
        if files is None:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
        return {"siblings": [{"rfilename": f} for f in files]}
    monkeypatch.setattr(mod, "_http_get_json", get)


def _error(monkeypatch, files) -> str:
    _repo(monkeypatch, files)
    with pytest.raises(SystemExit) as e:
        mod.fetch_model("org/model", None)
    return str(e.value)


def test_a_gguf_repo_points_at_the_source_model(monkeypatch):
    msg = _error(monkeypatch, ["model-Q4_K_M.gguf", "README.md"])
    assert "GGUF" in msg and "source model" in msg


def test_an_onnx_repo_points_at_the_source_model(monkeypatch):
    msg = _error(monkeypatch, ["onnx/model.onnx", "README.md"])
    assert "ONNX" in msg and "source model" in msg


def test_any_other_repo_without_config_says_so_plainly(monkeypatch):
    msg = _error(monkeypatch, ["README.md", "weights.bin"])
    assert "has no config.json" in msg and "GGUF" not in msg and "Mistral" not in msg


def test_a_missing_model_is_not_found(monkeypatch):
    assert "not found on HuggingFace" in _error(monkeypatch, None)
