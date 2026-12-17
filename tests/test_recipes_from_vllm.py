"""Recipes for any model: new-model reads the model's recipe on recipes.vllm.ai.

The platform's built-in recipes (recipes.py) cover the models proven live on
it. For every other model, new-model reads https://recipes.vllm.ai/<model>.json
and applies what it states: the image, the parsers, the flags and environment,
per-GPU layouts (presets) and per-GPU-generation flags. Found live (Stockholm,
2026-12-05): Qwen/Qwen4-35B-A3B was deployed on the platform image (vLLM
v0.33.0), which cannot load its architecture; its recipe names the image
vllm/vllm-openai:qwen4.

The fixtures are the two recipes as recipes.vllm.ai served them on 2026-12-05.
"""
from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest

from recommend_instance import recipes, vllm_recipes
from recommend_instance.recipes import CUDA_COMPAT_LD_LIBRARY_PATH

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "vllm_recipes"
# conftest stubs the network for every test; the fetch tests use the real one.
REAL_FETCH = vllm_recipes._fetch


def _fixture(model_id: str) -> dict:
    return json.loads((FIXTURES / (model_id.replace("/", "__") + ".json")).read_text(encoding="utf-8"))


def _tokens_after(args: tuple[str, ...], flag: str) -> str:
    return args[args.index(flag) + 1]


class TestQwen4:
    @pytest.fixture
    def recipe(self):
        return vllm_recipes.from_json(_fixture("Qwen/Qwen4-35B-A3B"), "Qwen/Qwen4-35B-A3B")

    def test_the_models_own_image(self, recipe):
        assert recipe.image == "vllm/vllm-openai:qwen4"      # docker_image.nvidia

    def test_parsers(self, recipe):
        assert recipe.tool_call_parser == "qwen4"
        assert recipe.reasoning_parser == "qwen4"

    def test_base_flags_without_the_ones_the_platform_sets(self, recipe):
        assert "--trust-remote-code" in recipe.extra_args
        assert "--enable-prefix-caching" in recipe.extra_args
        for owned in ("--max-model-len", "--tool-call-parser", "--reasoning-parser", "--enable-auto-tool-choice"):
            assert owned not in recipe.extra_args

    def test_opt_in_features_are_not_enabled_and_drafts_are_kept_apart(self, recipe):
        everything = recipe.extra_args + tuple(a for v in recipe.gpu_args.values() for a in v)
        # a draft model is used only where it pays, sized (tests/test_speculative_decoding.py)
        assert "--speculative-config" not in everything
        assert recipe.speculative[0] == "--speculative-config"
        assert "--language-model-only" not in everything     # text_only is opt-in

    def test_environment(self, recipe):
        env = dict(recipe.extra_env)
        assert env["VLLM_USE_RUST_FRONTEND"] == "1"           # default_frontend: rust
        # The model's own image is built for a newer CUDA than the nodes' driver.
        assert env["LD_LIBRARY_PATH"] == CUDA_COMPAT_LD_LIBRARY_PATH

    def test_generation_flags_land_on_that_generations_gpus(self, recipe):
        for gpu in ("H200 141GB", "H100 80GB", "B200 180GB", "B300 288GB", "RTX PRO 6000"):
            args = recipe.gpu_args[gpu]
            assert _tokens_after(args, "--kv-cache-dtype") == "nvfp4", gpu
            assert "--disable-flashinfer-autotune" in args
            assert "--max-model-len" not in args              # the platform sets maxModelLen
        for gpu in ("L4", "L40S", "A10G", "A100 80GB"):          # Ada / Ampere: no override in the recipe
            assert gpu not in recipe.gpu_args

    def test_no_nvidia_layout_so_any_gpu_that_fits(self, recipe):
        assert dict(recipe.layouts) == {}                     # its presets are Ascend only
        assert recipes.documented_gpus(recipe) == ()

    def test_provenance(self, recipe):
        assert recipe.source == "https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B"
        assert recipe.checked == "2026-12-04"                 # the recipe's meta.date_updated


class TestErgoMatchesTheBuiltInRecipe:
    """The built-in Ergo recipe was proven live; the generic reader of the same
    source must arrive at the same serving decisions."""

    @pytest.fixture
    def recipe(self):
        return vllm_recipes.from_json(_fixture("Amazon-FMR/Ergo"), "Amazon-FMR/Ergo")

    def test_image_parsers_and_expert_parallel(self, recipe):
        assert recipe.image == "vllm/vllm-openai:amazon-fmr-ergo"
        assert (recipe.tool_call_parser, recipe.reasoning_parser) == ("ergo", "ergo")
        assert recipe.expert_parallel is True
        assert "--tool-strict-level" in recipe.extra_args

    def test_the_layouts(self, recipe):
        assert set(recipe.layouts) == {"H200 141GB", "B300 288GB"}   # GB200/GB300 are not EC2 types
        h200, b300 = recipe.layouts["H200 141GB"], recipe.layouts["B300 288GB"]
        assert (h200.tp, h200.dp) == (4, 2) and (b300.tp, b300.dp) == (8, 1)
        assert _tokens_after(h200.extra_args, "--moe-backend") == "marlin"
        assert _tokens_after(b300.extra_args, "--moe-backend") == "deep_gemm_mega_moe"
        assert dict(h200.env)["VLLM_ENGINE_READY_TIMEOUT_S"] == "1800"

    def test_layout_flags_are_fields_not_raw_flags(self, recipe):
        for layout in recipe.layouts.values():
            for flag in ("--tensor-parallel-size", "--data-parallel-size", "--data-parallel-size-local",
                         "--data-parallel-multi-port-external-lb"):
                assert flag not in layout.extra_args

    def test_each_gpu_gets_the_command_its_page_renders(self):
        # The saved site (conftest): /hw/h200.json renders single_node_tep (TP8)
        # and /hw/b300.json the b300_tp8 preset. A GPU's page is the command the
        # site shows as verified on that GPU; a preset's `default: true` only
        # orders the preset list (H200's is single_node_dep, TP4 x DP2) and is
        # not read in its place.
        r = recipes.recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo")
        h200, b300 = r.layouts["H200 141GB"], r.layouts["B300 288GB"]
        assert (h200.tp, h200.dp, b300.tp, b300.dp) == (8, 1, 8, 1)
        assert "--moe-backend" not in h200.extra_args
        assert "--all2all-backend" not in h200.extra_args
        assert _tokens_after(b300.extra_args, "--moe-backend") == "deep_gemm_mega_moe"
        assert "--speculative-config" not in h200.extra_args + b300.extra_args

    def test_no_strategy_page_is_read_in_place_of_a_gpu_page(self, monkeypatch):
        seen = []
        real = vllm_recipes._fetch
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: seen.append(url) or real(url))
        vllm_recipes._HW_CACHE.clear()
        recipes.recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo")
        assert not [u for u in seen if "/strategies/single_node" in u]


class TestLookup:
    def test_a_model_without_a_built_in_recipe_is_read_from_the_site(self, monkeypatch):
        seen = []
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: seen.append(url) or _fixture("Qwen/Qwen4-35B-A3B"))
        r = recipes.recipe_for("Qwen4MoeForConditionalGeneration", "Qwen/Qwen4-35B-A3B")
        assert r is not None and r.image == "vllm/vllm-openai:qwen4"
        # The recipe, then the site's resolved command for each EC2 GPU type it renders.
        assert seen[0] == "https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.json"
        assert all(u.startswith("https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B/hw/") for u in seen[1:])

    def test_read_once_per_model(self, monkeypatch):
        seen = []
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: seen.append(url) or _fixture("Qwen/Qwen4-35B-A3B"))
        for _ in range(3):
            recipes.recipe_for("Qwen4MoeForConditionalGeneration", "Qwen/Qwen4-35B-A3B")
        assert len(seen) == len(set(seen))

    def test_no_recipe_on_the_site(self, monkeypatch):
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: None)      # 404
        assert recipes.recipe_for("LlamaForCausalLM", "org/llama") is None
        assert vllm_recipes.lookup_note("org/llama") == ""

    def test_site_unreachable_is_a_note_not_an_error(self, monkeypatch):
        def down(url):
            raise vllm_recipes.RecipeUnavailable("timed out")
        monkeypatch.setattr(vllm_recipes, "_fetch", down)
        assert recipes.recipe_for("LlamaForCausalLM", "org/other") is None
        assert "recipes.vllm.ai" in vllm_recipes.lookup_note("org/other")

    def test_a_malformed_recipe_is_ignored(self, monkeypatch):
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: {"model": "not a mapping"})
        assert recipes.recipe_for("LlamaForCausalLM", "org/broken") is None
        assert "could not read" in vllm_recipes.lookup_note("org/broken")

    def test_fetch_maps_404_to_none_and_other_failures_to_unavailable(self, monkeypatch):
        def raising(exc):
            def opener(*a, **k):
                raise exc
            return opener
        monkeypatch.setattr(vllm_recipes.urllib.request, "urlopen",
                            raising(urllib.error.HTTPError("u", 404, "Not Found", {}, None)))
        assert REAL_FETCH("https://recipes.vllm.ai/x/y.json") is None
        monkeypatch.setattr(vllm_recipes.urllib.request, "urlopen", raising(urllib.error.URLError("down")))
        with pytest.raises(vllm_recipes.RecipeUnavailable):
            REAL_FETCH("https://recipes.vllm.ai/x/y.json")

    def test_only_a_hugging_face_model_id_is_looked_up(self, monkeypatch):
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: pytest.fail(f"fetched {url}"))
        assert recipes.recipe_for("LlamaForCausalLM", "../../etc/passwd") is None
        assert recipes.recipe_for("LlamaForCausalLM", "") is None


class TestFormatDetails:
    def _minimal(self, **model):
        return {"meta": {"date_updated": "2026-12-01", "hardware": {}}, "model": {"base_args": [], **model},
                "features": {}, "opt_in_features": [], "presets": {}, "hardware_overrides": {}}

    def test_image_as_a_string(self):
        r = vllm_recipes.from_json(self._minimal(docker_image="vllm/vllm-openai:gemma4"), "o/m")
        assert r.image == "vllm/vllm-openai:gemma4"

    def test_no_nvidia_image_means_the_platform_image_and_no_compat_libraries(self):
        r = vllm_recipes.from_json(self._minimal(docker_image={"amd": "vllm/vllm-openai-rocm:x"}), "o/m")
        assert r.image == ""
        assert "LD_LIBRARY_PATH" not in dict(r.extra_env)

    def test_unsupported_gpus_are_recorded(self):
        doc = self._minimal()
        doc["meta"]["hardware"] = {"h100": "unsupported", "h200": "verified"}
        r = vllm_recipes.from_json(doc, "o/m")
        assert r.unsupported_gpus == ("h100",)

    def test_a_specific_gpu_override_beats_its_generation(self):
        doc = self._minimal()
        doc["hardware_overrides"] = {"hopper": {"extra_args": ["--max-num-seqs", "64"]},
                                     "h200": {"extra_args": ["--max-num-seqs", "128"]}}
        r = vllm_recipes.from_json(doc, "o/m")
        assert _tokens_after(r.gpu_args["H200 141GB"], "--max-num-seqs") == "128"
        assert _tokens_after(r.gpu_args["H100 80GB"], "--max-num-seqs") == "64"

    def test_rust_frontend_marked_unsupported_is_not_forced(self):
        r = vllm_recipes.from_json(self._minimal(default_frontend="rust", rust_frontend="unsupported"), "o/m")
        assert "VLLM_USE_RUST_FRONTEND" not in dict(r.extra_env)


def _doc(**model):
    return {"meta": {"date_updated": "2026-12-01", "hardware": {}}, "model": {"base_args": [], **model},
            "features": {}, "opt_in_features": [], "presets": {}, "hardware_overrides": {}}


class TestUntrustedRecipe:
    """recipes.vllm.ai is external data: nothing in it may shape the manifest
    beyond the values the platform expects (review, 2026-12-05)."""

    @pytest.mark.parametrize("image", ['x"\n  extraEnv:\n    A: b', "vllm/vllm-openai:qwen4 # c", "a b", "UPPER/Case:x"])
    def test_an_invalid_image_discards_the_recipe(self, monkeypatch, image):
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: _doc(docker_image=image))
        assert recipes.recipe_for("NewForCausalLM", "org/hostile") is None
        assert "not a valid image" in vllm_recipes.lookup_note("org/hostile")

    @pytest.mark.parametrize("feature,args", [
        ("tool_calling", ["--enable-auto-tool-choice", "--tool-call-parser", "x\n  image: evil"]),
        ("reasoning", ["--reasoning-parser", "a: b"]),
    ])
    def test_an_invalid_parser_name_discards_the_recipe(self, monkeypatch, feature, args):
        doc = _doc()
        doc["features"] = {feature: {"args": args}}
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: doc)
        assert recipes.recipe_for("NewForCausalLM", "org/hostile2") is None

    @pytest.mark.parametrize("key", ["A: b", "X\nY", "1ABC", ""])
    def test_an_invalid_env_name_discards_the_recipe(self, monkeypatch, key):
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: _doc(base_env={key: "1"}))
        assert recipes.recipe_for("NewForCausalLM", "org/hostile3") is None

    def test_a_flag_that_is_not_a_flag_name_discards_the_recipe(self, monkeypatch):
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: _doc(base_args=["--ok", "1", "--bad\nflag"]))
        assert recipes.recipe_for("NewForCausalLM", "org/hostile4") is None


class TestRecipeImageOnlyWhenNeeded:
    """A recipe's image replaces the platform's tested image only for a model
    the platform's vLLM release cannot load."""

    def _with(self, monkeypatch, served):
        from recommend_instance import vllm_support
        monkeypatch.setattr(vllm_support, "supported_architectures", lambda tag: served)
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: _doc(docker_image="vllm/vllm-openai:gemma4"))

    def test_served_architecture_keeps_the_platform_image(self, monkeypatch):
        self._with(monkeypatch, frozenset({"Gemma4ForCausalLM"}))
        r = recipes.recipe_for("Gemma4ForCausalLM", "org/gemma")
        assert r is not None and r.image == ""
        assert "LD_LIBRARY_PATH" not in dict(r.extra_env)
        assert any("vllm/vllm-openai:gemma4" in n and "not needed" in n for n in r.notes)

    def test_unserved_architecture_takes_the_recipe_image(self, monkeypatch):
        self._with(monkeypatch, frozenset({"LlamaForCausalLM"}))
        r = recipes.recipe_for("Gemma4ForCausalLM", "org/gemma2")
        assert r.image == "vllm/vllm-openai:gemma4"
        assert dict(r.extra_env)["LD_LIBRARY_PATH"] == CUDA_COMPAT_LD_LIBRARY_PATH

    def test_unknown_registry_takes_the_recipe_image_and_says_so(self, monkeypatch):
        self._with(monkeypatch, None)
        r = recipes.recipe_for("Gemma4ForCausalLM", "org/gemma3")
        assert r.image == "vllm/vllm-openai:gemma4"
        assert any("could not be checked" in n for n in r.notes)

    def test_a_tag_is_pinned_to_the_build_it_points_to(self, monkeypatch):
        from recommend_instance import image_registry, vllm_support
        digest = "sha256:" + "a" * 64
        monkeypatch.setattr(vllm_support, "supported_architectures", lambda tag: frozenset())
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: _doc(docker_image="vllm/vllm-openai:nightly"))
        monkeypatch.setattr(image_registry, "resolve", lambda ref: image_registry.ImageInfo(digest, "13.2.1"))
        r = recipes.recipe_for("NewForCausalLM", "org/nightly")
        assert r.image == f"vllm/vllm-openai:nightly@{digest}"

    def test_a_tag_that_cannot_be_resolved_is_flagged(self, monkeypatch):
        from recommend_instance import vllm_support
        monkeypatch.setattr(vllm_support, "supported_architectures", lambda tag: frozenset())
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: _doc(docker_image="vllm/vllm-openai:nightly"))
        r = recipes.recipe_for("NewForCausalLM", "org/nightly")
        assert r.image == "vllm/vllm-openai:nightly"
        assert any("could not be resolved" in w for w in r.warnings)

    def test_the_recipes_own_library_path_is_kept(self):
        r = vllm_recipes.from_json(_doc(docker_image="vllm/vllm-openai:x", base_env={"LD_LIBRARY_PATH": "/opt/x"}),
                                   "o/m")
        assert dict(r.extra_env)["LD_LIBRARY_PATH"] == "/opt/x"


class TestFlagForms:
    def test_equals_form_is_filtered_like_the_spaced_form(self):
        r = vllm_recipes.from_json(_doc(base_args=["--max-model-len=32768", "--gpu-memory-utilization=0.9",
                                                   "--enable-prefix-caching"]), "o/m")
        assert r.extra_args == ("--enable-prefix-caching",)

    def test_short_parallelism_flags_are_filtered(self):
        r = vllm_recipes.from_json(_doc(base_args=["--trust-remote-code", "-tp", "8", "-dp", "2"]), "o/m")
        assert r.extra_args == ("--trust-remote-code",)

    def test_a_preset_in_equals_form_still_gives_its_layout(self):
        doc = _doc()
        doc["presets"] = {"h200": {"hardware": "h200", "strategy": "single_node_tp", "default": True,
                                   "args": ["--tensor-parallel-size=8", "--max-num-seqs=64"]}}
        r = vllm_recipes.from_json(doc, "o/m")
        layout = r.layouts["H200 141GB"]
        assert (layout.tp, layout.dp) == (8, 1)
        assert layout.extra_args == ("--max-num-seqs", "64")
