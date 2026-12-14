"""The llm-d kinds take a model's environment (extraEnv), and new-model sizes
the cold start of a model that scales to zero.

Scale to zero runs on the llm-d tier: its router holds a request while a model
starts from zero (--min-replicas 0 writes an LLMDEndpoint). Models such as
Qwen4-35B-A3B and Amazon-FMR/Ergo need container environment from their recipe
(CUDA forward compatibility, start-up timeouts, the Rust front end), which only
VLLMEndpoint carried, so they could not scale to zero (2026-12-05).

- LLMDEndpoint and LLMDDisaggEndpoint gain extraEnv, as VLLMEndpoint: a
  per-model ConfigMap read through envFrom. The ConfigMap is always created
  (no pod changes); the envFrom entry is there only when extraEnv is set, so a
  running llm-d model's pod template does not change on upgrade (an empty list
  is dropped by Kubernetes).
- new-model writes extraEnv for the llm-d kinds too, and for --min-replicas 0
  sets coldStartTimeoutSeconds from the model's expected cold start (node,
  image, weights, engine), within the router's 900 s, and says so when the
  model cannot start that fast.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from recommend_instance import catalog, cli
from recommend_instance.model import ModelSpec
from recommend_instance.render import cold_start_seconds, scale_to_zero_after
from new_model_output import manifest as _show_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}
KINDS = {"llmd-endpoint": ["vllmdeployment"], "llmd-disagg-endpoint": ["prefilldeployment", "decodedeployment"]}


def rgd(name: str) -> dict:
    return yaml.safe_load((ROOT / f"platform/config/kro/{name}.yaml").read_text(encoding="utf-8"))


def resource(doc: dict, rid: str) -> dict:
    return next(r for r in doc["spec"]["resources"] if r["id"] == rid)


def vllm_container(dep: dict) -> dict:
    cs = dep["template"]["spec"]["template"]["spec"]["containers"]
    return next(c for c in cs if c["name"] in ("vllm", "modelserver") or "vllm" in c["name"])


class TestServingKinds:
    @pytest.mark.parametrize("name", KINDS)
    def test_the_field(self, name):
        assert rgd(name)["spec"]["schema"]["spec"]["extraEnv"] == "map[string]string"

    @pytest.mark.parametrize("name", KINDS)
    def test_a_configmap_carries_it(self, name):
        cm = resource(rgd(name), "llmdenv")["template"]
        assert cm["kind"] == "ConfigMap"
        assert cm["metadata"]["name"] == "${schema.metadata.name}-llmd-env"
        assert cm["data"] == "${schema.spec.?extraEnv.orValue({})}"

    @pytest.mark.parametrize("name,deployments", KINDS.items())
    def test_envfrom_only_when_set(self, name, deployments):
        doc = rgd(name)
        for rid in deployments:
            env_from = vllm_container(resource(doc, rid))["envFrom"]
            # dyn(): kro type-checks a map literal against EnvFromSource (its bool
            # field fails a map of strings); proven live, kro renders no envFrom
            # without extraEnv (2026-12-05). The disaggregated pools also read
            # their role's ConfigMap, after the common one.
            common = ('(schema.spec.?extraEnv.orValue({}).size() > 0 ? '
                      '[{"configMapRef": {"name": schema.metadata.name + "-llmd-env"}}] : [])')
            if name == "llmd-disagg-endpoint":
                role = "prefill" if rid.startswith("prefill") else "decode"
                role_env = (f'(schema.spec.?{role}ExtraEnv.orValue({{}}).size() > 0 ? '
                            f'[{{"configMapRef": {{"name": schema.metadata.name + "-{role}-env"}}}}] : [])')
                assert env_from == "${dyn(" + common + " + " + role_env + ")}"
            else:
                assert env_from == "${dyn(" + common[1:-1] + ")}"


class TestDisaggregatedRoleEnvironment:
    def test_each_role_has_its_configmap(self):
        doc = rgd("llmd-disagg-endpoint")
        for rid, field, suffix in (("llmprefillenv", "prefillExtraEnv", "prefill-env"),
                                   ("llmdecodeenv", "decodeExtraEnv", "decode-env")):
            cm = resource(doc, rid)["template"]
            assert cm["metadata"]["name"] == "${schema.metadata.name}-" + suffix
            assert cm["data"] == "${schema.spec.?" + field + ".orValue({})}"


def qwen4() -> ModelSpec:
    return ModelSpec(model_id="org/moe-a3b", params=int(35e9), num_layers=40, hidden_size=2048, num_heads=16,
                     num_kv_heads=2, head_dim=256, vocab_size=150000, max_position=262144,
                     architecture="Qwen3MoeForCausalLM", is_moe=True, num_experts=256, active_experts=8,
                     active_params=int(3e9))


def huge() -> ModelSpec:
    """An Ergo-sized checkpoint: 626 GB of weights."""
    return ModelSpec(model_id="org/huge", params=int(1.1e12), num_layers=64, hidden_size=8192, num_heads=64,
                     num_kv_heads=8, head_dim=128, vocab_size=150000, max_position=131072,
                     architecture="Qwen3MoeForCausalLM", is_moe=True, num_experts=256, active_experts=8,
                     active_params=int(55e9), checkpoint_quant="mxfp4", checkpoint_quant_method="mxfp4",
                     checkpoint_bytes=626_000_000_000)


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv, spec):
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


def _manifest(out: str) -> dict:
    return _show_manifest(out)


class TestNewModel:
    def test_an_llm_d_model_gets_its_environment(self, new_model, monkeypatch):
        from recommend_instance import render
        monkeypatch.setattr(render, "recipe_env", lambda *a, **k: (("VLLM_USE_RUST_FRONTEND", "1"),))
        code, out, err = new_model(["--min-replicas", "0"], qwen4())
        assert code == 0, out + err
        m = _manifest(out)
        assert m["kind"] == "LLMDEndpoint"
        assert m["spec"]["extraEnv"]["VLLM_USE_RUST_FRONTEND"] == "1"

    def test_the_cold_start_is_sized_for_the_model(self, new_model):
        code, out, err = new_model(["--min-replicas", "0"], qwen4())
        assert code == 0, out + err
        spec = _manifest(out)["spec"]
        assert 600 <= spec["coldStartTimeoutSeconds"] <= 900
        assert "cold start" in " ".join(w for w in out.split() if w != "│").lower()

    def test_a_model_that_loads_fast_idles_about_ten_minutes(self):
        # node + image + engine alone are ~8.5 min; with the margin, 11 min
        assert scale_to_zero_after(weights_gib=15, streamed=True) == 660

    def test_a_downloaded_model_idles_longer_than_the_same_streamed(self):
        assert scale_to_zero_after(weights_gib=65, streamed=False) > scale_to_zero_after(weights_gib=65, streamed=True)

    def test_a_slow_loading_model_is_not_stopped_during_its_first_load(self, new_model):
        """KEDA may stop a new model scaleToZeroAfterSeconds after it is created
        (initialCooldownPeriod), loaded or not. Ergo (583 GiB) took ~20 min to
        load and was stopped at 10 min without a request (2026-12-05)."""
        code, out, err = new_model(["--min-replicas", "0"], huge())
        assert code == 0, out + err
        spec = _manifest(out)["spec"]
        secs = cold_start_seconds(weights_gib=626e9 / 2**30, streamed=False)
        assert spec["scaleToZeroAfterSeconds"] >= secs * 1.25
        assert spec["scaleToZeroAfterSeconds"] % 60 == 0

    def test_a_model_too_slow_to_start_from_zero_is_warned_about(self, new_model):
        code, out, err = new_model(["--min-replicas", "0"], huge())
        text = " ".join((out + err).split())
        assert "900" in text and "minutes" in text and "--min-replicas 1" in text


class TestColdStart:
    def test_small_streamed_model(self):
        assert cold_start_seconds(weights_gib=15, streamed=True) < 600

    def test_downloaded_is_slower_than_streamed(self):
        assert cold_start_seconds(weights_gib=100, streamed=False) > cold_start_seconds(weights_gib=100, streamed=True)

    def test_ergo_from_the_cache_takes_about_twenty_minutes(self):
        # measured 2026-12-05: ~19.5 min from pod start, plus ~2 min for the node
        assert 900 < cold_start_seconds(weights_gib=583, streamed=True) < 1800
