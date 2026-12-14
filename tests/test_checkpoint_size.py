"""A pre-quantized checkpoint is sized from its files (review, 2026-12-05).

deepseek-ai/DeepSeek-V3's model.safetensors.index.json says total_size
1.369 TB; its safetensors files hold 688.6 GB. The index was trusted, so the
FP8 model was sized at twice its weight (a 5-node plan instead of one 8x H200
node). The files' sizes are what a node downloads and holds: they come first,
the index only when the file list is not available.
"""
from __future__ import annotations

from recommend_instance import model as mod


def fake(index_total, files):
    def get(url, token):
        if url.endswith("model.safetensors.index.json"):
            if index_total is None:
                raise OSError("no index")
            return {"metadata": {"total_size": index_total}}
        if "?blobs=true" in url:
            if files is None:
                raise OSError("no listing")
            return {"siblings": [{"rfilename": f"model-{i:05d}.safetensors", "size": n} for i, n in enumerate(files)]
                    + [{"rfilename": "config.json", "size": 1000}]}
        raise AssertionError(url)
    return get


def test_the_files_win_over_a_wrong_index(monkeypatch):
    monkeypatch.setattr(mod, "_http_get_json", fake(1_369_000_000_000, [344_300_000_000, 344_300_000_000]))
    assert mod._checkpoint_bytes("deepseek-ai/DeepSeek-V3", None) == 688_600_000_000


def test_the_index_when_the_files_are_not_listed(monkeypatch):
    monkeypatch.setattr(mod, "_http_get_json", fake(40_000_000_000, None))
    assert mod._checkpoint_bytes("o/m", None) == 40_000_000_000


def test_unknown(monkeypatch):
    monkeypatch.setattr(mod, "_http_get_json", fake(None, None))
    assert mod._checkpoint_bytes("o/m", None) == 0


def test_only_the_files_vllm_loads(monkeypatch):
    # openai/gpt-oss-120b also ships its weights again under original/ (and metal/):
    # vLLM loads the safetensors at the top of the repo.
    def get(url, token):
        if "?blobs=true" in url:
            return {"siblings": [{"rfilename": "model-00000-of-00002.safetensors", "size": 32_000_000_000},
                                 {"rfilename": "model-00001-of-00002.safetensors", "size": 33_000_000_000},
                                 {"rfilename": "original/model--00001-of-00007.safetensors", "size": 60_000_000_000},
                                 {"rfilename": "metal/model.bin", "size": 60_000_000_000}]}
        raise OSError("no index")
    monkeypatch.setattr(mod, "_http_get_json", get)
    assert mod._checkpoint_bytes("openai/gpt-oss-120b", None) == 65_000_000_000
