"""The context length a model is served with (maxModelLen).

Until 2026-12-05 every manifest said maxModelLen: 8192 (--seq's default):
long-context models were cut to 8K (Ergo supports 1,048,576 tokens, Qwen4
262,144), and a model whose window is under 8K did not start at all (vLLM
refuses a max_model_len above the model's window).

Now, by default, the manifest says maxModelLen: -1: vLLM v0.33 uses the
model's full window when the node's KV cache holds it, otherwise the most it
holds ("Auto-fit max_model_len: reduced from N to M"), and logs which. The
instance is still sized for an 8K sequence (or the model's window when
shorter), so no recommendation got more expensive. An explicit --seq N pins N;
above the model's window it is refused, unless the model's config extends the
window by RoPE scaling (vLLM then allows more, and checks itself).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from recommend_instance import catalog, cli, context
from recommend_instance.model import ModelSpec
from new_model_output import manifest as _show_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}


def qwen(window: int = 131072, rope_scaled: bool = False) -> ModelSpec:
    return ModelSpec(model_id="org/qwen-8b", params=int(8e9), num_layers=36, hidden_size=4096, num_heads=32,
                     num_kv_heads=8, head_dim=128, vocab_size=151936, max_position=window,
                     architecture="Qwen3ForCausalLM", rope_scaled=rope_scaled)


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv, spec):
        # The decision box wraps long rows: compare text, not line breaks.
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: spec)
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "eu-north-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "static catalog"))
        try:
            code = cli.main([spec.model_id, *argv, "--show-manifest"])
        except SystemExit as e:
            out, err = capsys.readouterr()
            return (e.code, out, err) if isinstance(e.code, int) else (1, out, err + str(e.code))
        out, err = capsys.readouterr()
        return code, out, err

    return run


def _spec(out: str) -> dict:
    return _show_manifest(out)["spec"]


class TestDefault:
    def test_the_manifest_lets_vllm_fit_the_models_window(self, new_model):
        code, out, err = new_model([], qwen())
        assert code == 0, out + err
        assert _spec(out)["maxModelLen"] == context.AUTO_MAX_MODEL_LEN == -1

    def test_the_output_says_what_the_model_gets(self, new_model):
        _, out, _ = new_model([], qwen())
        assert "131,072" in out                       # the model's window
        context = next(ln for ln in out.splitlines() if ln.lstrip("│ ").startswith("Context"))
        assert "tokens per request" in context        # what one request gets
        _, out, _ = new_model(["--verbose"], qwen())
        assert "sized for an 8,192-token" in " ".join(w for w in out.split() if w != "│")      # what the instance was chosen for

    def test_sizing_is_unchanged_so_no_recommendation_gets_more_expensive(self, new_model):
        _, auto, _ = new_model([], qwen())
        _, pinned, _ = new_model(["--seq", "8192"], qwen())
        assert _spec(auto)["instanceType" if "instanceType" in _spec(auto) else "gpuCount"] == \
            _spec(pinned)["instanceType" if "instanceType" in _spec(pinned) else "gpuCount"]
        assert _spec(auto)["minVramPerGpuGiB"] == _spec(pinned)["minVramPerGpuGiB"]

    def test_a_model_with_a_short_window_starts(self, new_model):
        code, out, err = new_model([], qwen(window=4096))
        assert code == 0, out + err
        assert _spec(out)["maxModelLen"] == -1        # not 8192: vLLM would refuse it
        _, out, _ = new_model(["--verbose"], qwen(window=4096))
        assert "sized for a 4,096-token" in " ".join(w for w in out.split() if w != "│")

    def test_multinode_too(self, new_model):
        code, out, err = new_model(["--nodes", "2", "--instance-type", "g6.8xlarge"], qwen())
        assert code == 0, out + err
        assert _spec(out)["maxModelLen"] == -1


class TestExplicit:
    def test_seq_pins_the_length(self, new_model):
        _, out, _ = new_model(["--seq", "32768"], qwen())
        assert _spec(out)["maxModelLen"] == 32768

    def test_beyond_the_window_is_refused_with_why(self, new_model):
        code, out, err = new_model(["--seq", "262144"], qwen())
        assert code != 0
        text = out + err
        assert "131,072" in text and "262,144" in text
        assert "omit --seq" in text                   # the way to the full window

    def test_beyond_the_window_with_rope_scaling_is_left_to_vllm(self, new_model):
        code, out, err = new_model(["--seq", "262144"], qwen(rope_scaled=True))
        assert code == 0, out + err
        assert _spec(out)["maxModelLen"] == 262144


class TestCapacity:
    def test_tokens_the_kv_cache_holds(self):
        inst = next(i for i in catalog.INSTANCES if i.name == "g6e.xlarge")      # 1x L40S
        tokens = context.kv_capacity_tokens(qwen(), "fp16", inst.total_vram_gb, weights_gb=15.3,
                                            engines=1)
        # (0.9 x 46 - 15.3 x 1.15) GiB / (2 x 36 x 8 x 128 x 2 B) ~ 160K tokens
        assert 100_000 < tokens < 250_000

    def test_data_parallel_engines_each_hold_their_own(self):
        one = context.kv_capacity_tokens(qwen(), "fp16", 1128, weights_gb=583, engines=1)
        two = context.kv_capacity_tokens(qwen(), "fp16", 1128, weights_gb=583, engines=2)
        assert two == one // 2

    def test_nothing_left(self):
        assert context.kv_capacity_tokens(qwen(), "fp16", 24, weights_gb=40, engines=1) == 0

    def test_summary(self):
        assert "full window" in context.summary(window=131072, capacity=500_000, sizing_seq=8192)
        s = context.summary(window=1_048_576, capacity=300_000, sizing_seq=8192)
        assert "300,000" in s and "1,048,576" in s


def test_the_serving_kinds_accept_auto():
    # -1 passes through string(schema.spec.maxModelLen) to --max-model-len.
    for name in ("vllm-endpoint", "llmd-endpoint", "llmd-disagg-endpoint", "multinode-endpoint"):
        rgd = yaml.safe_load((ROOT / f"platform/config/kro/{name}.yaml").read_text(encoding="utf-8"))
        field = rgd["spec"]["schema"]["spec"]["maxModelLen"]
        assert field.startswith("integer") and "minimum" not in field, (name, field)


class TestEngineOverhead:
    """vLLM's own memory beside the weights is a few GiB per GPU, not a share of
    the weights. Measured (benchmarks, us-west-2, 2026-12-05/06; gpu_memory_utilization
    0.9 x memory - weights - KV cache, per GPU, without speculative decoding):
    Qwen3-30B-A3B on H100 4.5 GiB, gpt-oss-120b on H100 4.5, Llama-3.3-70B TP8
    on H100 5.0, Ergo on B300 5.1. 15 % of the weights gave Matilda-Quokka-40B
    (73 GiB of weights, 96 KiB of KV per token) 28,900 tokens on one 96 GB GPU."""

    def test_a_large_model_keeps_its_context(self):
        m = qwen()
        per_token = context.kv_capacity_tokens(m, "fp16", 1000, weights_gb=0)
        free_gib = 96 * context.GPU_MEMORY_UTILIZATION - 72.83 - context.ENGINE_OVERHEAD_GIB
        held = context.kv_capacity_tokens(m, "fp16", 96, weights_gb=72.83, gpus=1)
        expected = per_token * free_gib / (1000 * context.GPU_MEMORY_UTILIZATION - context.ENGINE_OVERHEAD_GIB)
        assert held == pytest.approx(expected, rel=0.01)

    def test_each_gpu_pays_its_own(self):
        one = context.kv_capacity_tokens(qwen(), "fp16", 8 * 80, weights_gb=16, gpus=1)
        eight = context.kv_capacity_tokens(qwen(), "fp16", 8 * 80, weights_gb=16, gpus=8)
        assert eight < one
