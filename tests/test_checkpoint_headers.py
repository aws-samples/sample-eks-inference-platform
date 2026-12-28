"""new-model reads what a checkpoint holds from its safetensors headers.

The trending-models check (2026-12-19, 30 models against their cards): the
config-based estimate counted every tensor outside the routed experts as read
by every token. DeepSeek-V4.1-Flash came out at 228B active parameters (card:
16B; its 196B Engram table is a lookup), Qwen3.8-Flash-Next 61.6B (card: 6B
plus a 51B n-gram table and MTP), clef-2 25.6B (about 3B). NVFP4 and MXFP4
checkpoints were labelled int4 or fp8.

The fixtures are the models' headers as Hugging Face served them on
2026-12-19, folded (tensors that differ only in a layer or expert index are
one entry with a count). The expected values are the model cards'.
"""
from __future__ import annotations

import io
import json
import struct
import urllib.error
from pathlib import Path

import pytest

from recommend_instance import checkpoint as ck
from recommend_instance import model as mod
from recommend_instance.model import ModelSpec
from recommend_instance.throughput import step_profile, step_time
from recommend_instance.catalog import INSTANCES

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "st_headers"
B = 1e9


def facts(key: str, experts: int = 0) -> ck.Facts:
    rows = json.loads((FIXTURES / f"{key}.json").read_text(encoding="utf-8"))
    return ck.summarize([ck.Tensor(n, d, tuple(s), c) for n, d, s, c in rows], experts)


# key, (routed experts, per token) from config.json, card: total, active, format
CARDS = [
    ("deepseek-ai_DeepSeek-V4.1-Flash-1214", (384, 6), None, 16 * B, "mxfp4"),     # 16B in decode
    ("moonshotai_Kimi-K3.1-Pro", (896, 16), 2.78e12, 104 * B, "mxfp4"),
    ("Amazon-FMR_Ergo", (256, 8), 1.105e12, 55 * B, "mxfp4"),
    ("Qwen_Qwen4-35B-A3B", (256, 8), 56.8 * B, 3 * B, "bf16"),                      # + embedding and head
    ("Cloudflare_clef-2", (256, 8), 56.8 * B, 3 * B, "bf16"),
    ("nvidia_Qwen4-35B-A3B-NVFP4", (256, 8), 56.8 * B, 3 * B, "nvfp4"),
    ("Qwen_Qwen3.8-Flash-Next", (512, 10), 180 * B, 6 * B, "bf16"),
    ("thinkingmachines_Inkling-2-Mini", (128, 8), 26.4 * B, 3.4 * B, "nvfp4"),
    ("Zyphra_ZAYA1.5-8B-Diffusion", (16, 1), None, 1.3 * B, "bf16"),
]


class TestAgainstTheCards:
    @pytest.mark.parametrize("key,routing,total,active,fmt", CARDS)
    def test_active_parameters(self, key, routing, total, active, fmt):
        """Within 15 % plus the embedding and the LM head (counted as read, as
        the speed model's fits were made; the cards leave them out)."""
        f = facts(key, routing[0])
        assert active * 0.85 <= f.active_params(*routing) <= active * 1.15 + 1.4 * B

    @pytest.mark.parametrize("key,routing,total,active,fmt", [c for c in CARDS if c[2]])
    def test_total_parameters(self, key, routing, total, active, fmt):
        assert facts(key, routing[0]).total_params == pytest.approx(total, rel=0.02)

    @pytest.mark.parametrize("key,routing,total,active,fmt", CARDS)
    def test_weight_format(self, key, routing, total, active, fmt):
        assert facts(key, routing[0]).weight_format == fmt

    def test_lookup_tables_are_counted_apart(self):
        assert facts("deepseek-ai_DeepSeek-V4.1-Flash-1214", 384).lookup_params == pytest.approx(196 * B, rel=0.02)
        assert facts("Qwen_Qwen3.8-Flash-Next", 512).lookup_params == pytest.approx(51 * B, rel=0.02)
        assert facts("Qwen_Qwen4-35B-A3B", 256).lookup_params == pytest.approx(20 * B, rel=0.05)

    def test_draft_heads_are_not_read_by_every_token(self):
        """ZAYA1.5: 8.8B, plus 0.67B of draft heads (its card)."""
        f = facts("Zyphra_ZAYA1.5-8B-Diffusion", 16)
        assert f.side_params == pytest.approx(0.67 * B, rel=0.05)
        assert f.total_params - f.side_params == pytest.approx(8.8 * B, rel=0.03)

    def test_the_vision_tower_and_mtp_of_a_mistral_checkpoint(self):
        """NemoChonk-Flash: 422.1B in the language model, 24.1B active, MXFP4 experts."""
        f = facts("mistralai_NemoChonk-Flash-422B-A24B-Preview", 512)
        assert f.total_params - f.side_params == pytest.approx(422.1 * B, rel=0.01)
        assert f.active_params(512, 10) == pytest.approx(24.1 * B, rel=0.03)
        assert f.weight_format == "mxfp4"

    def test_experts_stacked_in_one_tensor_without_the_word_experts(self):
        """Ergo: feed_forward.up_proj [256, ...]; found by the config's expert count."""
        assert facts("Amazon-FMR_Ergo", 256).expert_params > 0.95 * 1.105e12
        assert facts("Amazon-FMR_Ergo", 0).expert_params == 0

    def test_mixed_formats_under_one_folded_name(self):
        """Inkling-2-Mini mixes NVFP4 and MXFP4 layers: each weight finds its own scale."""
        rows = [ck.Tensor("m.layers.0.experts.w_weight", "U8", (8, 64, 64), 3),
                ck.Tensor("m.layers.0.experts.w_weight_scale", "F8_E4M3", (8, 64, 8), 3),     # groups of 16
                ck.Tensor("m.layers.0.experts.w_weight", "U8", (8, 64, 32), 9),
                ck.Tensor("m.layers.0.experts.w_weight_scale", "U8", (8, 64, 2), 9)]           # groups of 32
        f = ck.summarize(rows, 8)
        assert f.expert_params == 2 * (8 * 64 * 64 * 3 + 8 * 64 * 32 * 9)
        assert f.weight_format == "mxfp4"

    def test_a_dense_model_with_a_small_vision_tower(self):
        f = facts("Qwen_Qwen3.8-27B")
        assert f.expert_params == 0 and f.side_params < 0.05 * f.total_params

    def test_fp8_block_scales_are_not_parameters(self):
        """DeepSeek-style FP8 (hydra-1-flash): weight + weight_scale_inv."""
        f = ck.summarize([ck.Tensor("m.layers.0.mlp.w.weight", "F8_E4M3", (2048, 4096)),
                          ck.Tensor("m.layers.0.mlp.w.weight_scale_inv", "F32", (16, 32))])
        assert f.total_params == 2048 * 4096 and f.weight_format == "fp8"

    def test_a_dense_fp4_checkpoint(self):
        f = facts("nvidia_NVIDIA-Nemotron-3.5-Decision-8B-NVFP4")
        assert f.total_params == pytest.approx(8.49 * B, rel=0.01) and f.weight_format == "nvfp4"


class TestHeaderValidation:
    @pytest.mark.parametrize("raw", [b"[]", b"not json", json.dumps({"t": {"dtype": "Q9", "shape": [1]}}).encode(),
                                     json.dumps({"t": {"dtype": "BF16", "shape": [-1]}}).encode(),
                                     json.dumps({"t": {"dtype": "BF16", "shape": "12"}}).encode()])
    def test_a_header_that_is_not_the_format_is_refused(self, raw):
        with pytest.raises(ck.HeaderError):
            ck.parse_header(raw)

    def test_metadata_is_skipped(self):
        raw = json.dumps({"__metadata__": {"format": "pt"}, "w": {"dtype": "BF16", "shape": [2, 3],
                                                                  "data_offsets": [0, 12]}}).encode()
        assert ck.parse_header(raw) == [("w", "BF16", (2, 3))]

    def _serve(self, monkeypatch, length: int, body: bytes):
        def get(url, token, first, last, ctx):
            return struct.pack("<Q", length) if first == 0 else body[: last - first + 1]
        monkeypatch.setattr(ck, "_get", get)

    @pytest.mark.parametrize("length", [0, ck.MAX_HEADER_BYTES + 1])
    def test_a_length_out_of_range_is_refused(self, monkeypatch, length):
        self._serve(monkeypatch, length, b"{}")
        with pytest.raises(ck.HeaderError):
            ck.read_header("org/m", "model.safetensors", None, None)

    def test_a_short_header_is_refused(self, monkeypatch):
        self._serve(monkeypatch, 100, b"{}")
        with pytest.raises(ck.HeaderError):
            ck.read_header("org/m", "model.safetensors", None, None)

    def test_the_headers_together_have_a_budget(self, monkeypatch):
        body = json.dumps({"w": {"dtype": "BF16", "shape": [2, 2]}}).encode()
        self._serve(monkeypatch, len(body), body)
        monkeypatch.setattr(ck, "MAX_TOTAL_HEADER_BYTES", 2 * len(body))
        assert ck.read_checkpoint("org/m", ["a.safetensors", "b.safetensors"], None, None) is not None
        assert ck.read_checkpoint("org/m", ["a.safetensors", "b.safetensors", "c.safetensors"], None, None) is None

    def test_an_unreadable_shard_means_no_facts(self, monkeypatch):
        def get(url, token, first, last, ctx):
            raise urllib.error.URLError("offline")
        monkeypatch.setattr(ck, "_get", get)
        assert ck.read_checkpoint("org/m", ["a.safetensors"], None, None) is None

    def test_too_many_shards_are_not_read(self):
        assert ck.read_checkpoint("org/m", [f"{i}.safetensors" for i in range(ck.MAX_SHARDS + 1)], None, None) is None

    def test_the_token_goes_to_hugging_face_only(self, monkeypatch):
        """Not to the file store Hugging Face redirects to (its URL is signed)."""
        seen = {}

        def urlopen(req, timeout, context):
            seen["redirected"], seen["first_hop"] = dict(req.headers), dict(req.unredirected_hdrs)
            return io.BytesIO(b"x" * 8)
        monkeypatch.setattr(ck.urllib.request, "urlopen", urlopen)
        ck._get("https://huggingface.co/org/m/resolve/main/a.safetensors", "hf_secret", 0, 7, None)
        assert "Authorization" not in seen["redirected"]
        assert seen["first_hop"]["Authorization"] == "Bearer hf_secret"


def _hub(monkeypatch, config: dict, files: list[str], header_facts):
    def get(url, token):
        if url.endswith("/config.json"):
            return config
        if "/resolve/" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
        return {"siblings": [{"rfilename": f, "size": 10 ** 9} for f in files], "safetensors": {"total": 3 * 10 ** 9}}
    monkeypatch.setattr(mod, "_http_get_json", get)
    monkeypatch.setattr(mod, "_checkpoint_facts", lambda _m, _t, _f, _e: header_facts)


DEEPSEEK_LIKE = {"architectures": ["DeepseekV4ForCausalLM"], "hidden_size": 5120, "num_hidden_layers": 40,
                 "num_attention_heads": 64, "num_key_value_heads": 1, "n_routed_experts": 384,
                 "num_experts_per_tok": 6, "moe_intermediate_size": 2304,
                 "quantization_config": {"quant_method": "fp8"}}


class TestFetchModel:
    def test_the_headers_decide_the_active_parameters_and_the_format(self, monkeypatch):
        _hub(monkeypatch, DEEPSEEK_LIKE, ["model-00001.safetensors"], facts("deepseek-ai_DeepSeek-V4.1-Flash-1214", 384))
        m = mod.fetch_model("deepseek-ai/DeepSeek-V4.1-Flash-1214", None)
        assert m.active_params == pytest.approx(16.5 * B, rel=0.05)      # was 228B from the config
        assert m.params == pytest.approx(763 * B, rel=0.01)
        assert m.checkpoint_quant == "mxfp4"                            # its config: fp8

    def test_without_headers_the_config_decides_as_before(self, monkeypatch):
        _hub(monkeypatch, DEEPSEEK_LIKE, ["model-00001.safetensors"], None)
        m = mod.fetch_model("org/DeepSeek-like", None)
        assert m.checkpoint_quant == "fp8" and m.params == 3 * 10 ** 9

    def test_an_awq_checkpoint_keeps_its_label(self, monkeypatch):
        cfg = {"architectures": ["LlamaForCausalLM"], "hidden_size": 4096, "num_hidden_layers": 32,
               "num_attention_heads": 32, "quantization_config": {"quant_method": "awq", "bits": 4}}
        _hub(monkeypatch, cfg, ["model.safetensors"], ck.Facts(8 * B, 8 * B, 0, 0, 0, "bf16"))
        assert mod.fetch_model("org/llama-awq", None).checkpoint_quant == "awq4"

    def test_a_dense_model_with_a_large_unread_part_is_sized_by_what_is_read(self, monkeypatch):
        cfg = {"architectures": ["X"], "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32}
        _hub(monkeypatch, cfg, ["model.safetensors"], ck.Facts(10 * B, 7 * B, 0, 0, 3 * B, "bf16"))
        assert mod.fetch_model("org/vlm", None).active_params == 7 * B

    def test_a_dense_model_with_a_small_unread_part_is_sized_as_before(self, monkeypatch):
        cfg = {"architectures": ["X"], "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32}
        _hub(monkeypatch, cfg, ["model.safetensors"], ck.Facts(10 * B, 9.8 * B, 0, 0, 0.2 * B, "bf16"))
        assert mod.fetch_model("org/vlm", None).active_params == 0

    def test_the_files_read_are_the_ones_vllm_loads(self):
        names = ["consolidated-00001.safetensors", "model-00001-of-00002.safetensors",
                 "model-00002-of-00002.safetensors", "original/model.safetensors", "README.md"]
        assert mod.weight_files(names) == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        assert mod.weight_files(["consolidated-00001.safetensors"]) == ["consolidated-00001.safetensors"]


def test_a_dense_model_reads_only_its_active_weights_per_step():
    h100 = next(i for i in INSTANCES if i.gpu.startswith("H100") and i.num_gpus == 1)
    base = dict(model_id="org/vlm", params=int(10 * B), num_layers=32, hidden_size=4096, num_heads=32,
                num_kv_heads=8, head_dim=128, vocab_size=32000, max_position=8192)
    full = step_time(step_profile(h100, ModelSpec(**base), "bf16"), 1)
    read = step_time(step_profile(h100, ModelSpec(**base, active_params=int(7 * B)), "bf16"), 1)
    assert read == pytest.approx(full * 0.7, rel=0.05)
