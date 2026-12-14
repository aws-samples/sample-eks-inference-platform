"""new-model stops when the serving image cannot load the model's architecture.

Found live (Stockholm, 2026-12-05): Qwen/Qwen4-35B-A3B (architecture
Qwen4MoeForConditionalGeneration) was deployed on the platform image, vLLM
v0.33.0, which does not know it. The pod crash-looped on a GPU node:
"model type qwen4_moe ... Transformers does not recognize this architecture".
The architectures a vLLM release serves are the keys of its model registry
(vllm/model_executor/models/registry.py at the release tag), so new-model can
check before anything is committed.

- An image from the model's recipe, or --vllm-image, is the operator's (or the
  recipe's) choice: not checked.
- Registry unreachable: a note, no stop.
- A model that ships its own modelling code (config.json auto_map) runs
  through vLLM's Transformers backend: not stopped.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from recommend_instance import catalog, cli, vllm_recipes, vllm_support
from recommend_instance.model import ModelSpec
from new_model_output import manifest as _show_manifest, manifest_text as _show_manifest_text  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}
# conftest stubs the network for every test; the fetch test uses the real one.
REAL_FETCH_REGISTRY = vllm_support._fetch_registry
REGISTRY = '''
_TEXT_GENERATION_MODELS = {
    # [Decoder-only]
    "LlamaForCausalLM": ("llama", "LlamaForCausalLM"),
    "Qwen3MoeForCausalLM": ("qwen3_moe", "Qwen3MoeForCausalLM"),
}
_MULTIMODAL_MODELS = {
    "Qwen4ExpForConditionalGeneration": ("qwen4_exp", "Qwen4ExpForConditionalGeneration"),
}
_PREVIOUSLY_SUPPORTED_MODELS = {
    "OldForCausalLM": "0.10.0",
}
'''


def _model(arch: str, model_id: str = "org/new-model", remote_code: bool = False) -> ModelSpec:
    return ModelSpec(model_id=model_id, params=int(35e9), num_layers=40, hidden_size=4096, num_heads=32,
                     num_kv_heads=4, head_dim=128, vocab_size=151936, max_position=262144, architecture=arch,
                     is_moe=True, num_experts=128, active_experts=8, has_remote_code=remote_code)


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)
    monkeypatch.setattr(vllm_support, "_fetch_registry", lambda tag: REGISTRY)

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


class TestRegistry:
    def test_architectures_are_the_registry_keys(self):
        archs = vllm_support.parse_registry(REGISTRY)
        assert {"LlamaForCausalLM", "Qwen3MoeForCausalLM", "Qwen4ExpForConditionalGeneration"} <= archs
        assert "OldForCausalLM" not in archs          # no longer served

    def test_the_platform_image_tag_is_read_from_terraform(self):
        tf = (ROOT / "terraform/30.eks/30.cluster/locals.tf").read_text(encoding="utf-8")
        tag = re.search(r'vllm_image_tag\s*=\s*"([^"]+)"', tf).group(1)
        assert vllm_support.platform_vllm_tag() == tag

    def test_registry_is_read_at_the_platforms_tag(self, monkeypatch):
        seen = []

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n=-1):
                return REGISTRY.encode()
        monkeypatch.setattr(vllm_support.urllib.request, "urlopen", lambda req, **k: seen.append(req.full_url) or Resp())
        REAL_FETCH_REGISTRY("v0.33.0")
        assert seen == ["https://raw.githubusercontent.com/vllm-project/vllm/v0.33.0/vllm/model_executor/models/registry.py"]


class TestCheck:
    def test_known_architecture(self, monkeypatch):
        monkeypatch.setattr(vllm_support, "_fetch_registry", lambda tag: REGISTRY)
        assert vllm_support.unsupported_reason(_model("LlamaForCausalLM"), image="") == ""

    def test_unknown_architecture_on_the_platform_image(self, monkeypatch):
        monkeypatch.setattr(vllm_support, "_fetch_registry", lambda tag: REGISTRY)
        why = vllm_support.unsupported_reason(_model("Qwen4MoeForConditionalGeneration"), image="")
        assert "Qwen4MoeForConditionalGeneration" in why and vllm_support.platform_vllm_tag() in why

    def test_an_image_chosen_for_the_model_is_not_checked(self, monkeypatch):
        monkeypatch.setattr(vllm_support, "_fetch_registry", lambda tag: pytest.fail("fetched"))
        assert vllm_support.unsupported_reason(_model("Qwen4MoeForConditionalGeneration"),
                                               image="vllm/vllm-openai:qwen4") == ""

    def test_own_modelling_code_runs_through_the_transformers_backend(self, monkeypatch):
        monkeypatch.setattr(vllm_support, "_fetch_registry", lambda tag: REGISTRY)
        assert vllm_support.unsupported_reason(_model("CustomForCausalLM", remote_code=True), image="") == ""

    def test_registry_unreachable_does_not_stop(self, monkeypatch):
        monkeypatch.setattr(vllm_support, "_fetch_registry", lambda tag: None)
        assert vllm_support.unsupported_reason(_model("Qwen4MoeForConditionalGeneration"), image="") == ""


class TestNewModel:
    def test_stops_before_writing_a_manifest_and_says_what_to_do(self, new_model):
        code, out, err = new_model([], _model("Qwen4MoeForConditionalGeneration"))
        assert code != 0
        text = out + err
        assert "Qwen4MoeForConditionalGeneration" in text
        assert "--vllm-image" in text                       # the way out
        assert "You'll deploy this" not in text             # no manifest

    def test_explicit_image_goes_ahead(self, new_model):
        code, out, err = new_model(["--vllm-image", "vllm/vllm-openai:nightly"],
                                   _model("Qwen4MoeForConditionalGeneration"))
        assert code == 0, out + err
        assert 'image: "vllm/vllm-openai:nightly"' in out

    def test_known_architecture_unchanged(self, new_model):
        code, out, err = new_model([], _model("LlamaForCausalLM"))
        assert code == 0, out + err

    def test_the_recipe_image_resolves_it(self, new_model, monkeypatch):
        doc = (Path(__file__).resolve().parent / "fixtures/vllm_recipes/Qwen__Qwen4-35B-A3B.json").read_text()
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: yaml.safe_load(doc))
        code, out, err = new_model(["--instance-type", "g7e.12xlarge"],
                                   _model("Qwen4MoeForConditionalGeneration", model_id="Qwen/Qwen4-35B-A3B"))
        assert code == 0, out + err
        manifest = _show_manifest(out)
        spec = manifest["spec"]
        assert spec["image"] == "vllm/vllm-openai:qwen4"
        assert spec["toolCallParser"] == "qwen4" and spec["reasoningParser"] == "qwen4"
        assert "--trust-remote-code" in spec["extraArgs"]
        # g7e: RTX PRO 6000, Blackwell -> the recipe's Blackwell flags
        assert spec["extraArgs"][spec["extraArgs"].index("--kv-cache-dtype") + 1] == "nvfp4"
        assert spec["extraEnv"]["VLLM_USE_RUST_FRONTEND"] == "1"
        assert spec["extraEnv"]["LD_LIBRARY_PATH"].startswith("/usr/local/cuda/compat:")


def test_the_explanation_names_the_way_to_go_ahead_on_the_platform_image():
    msg = vllm_support.explain("org/m", "org/m: its architecture X is not in vLLM v0.33.0 ...")
    tag = vllm_support.platform_vllm_tag()
    assert f"--vllm-image vllm/vllm-openai:{tag}" in msg       # e.g. vLLM's Transformers backend loads it
