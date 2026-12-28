"""A recipe's layout per GPU type comes from the site's resolved commands.

Until 2026-12-08 new-model read a recipe's per-GPU layout (TP x DP, flags,
environment) only from its `presets`: 9 of the 584 recipes on recipes.vllm.ai
have a default NVIDIA preset, so only Ergo and ERNIE ever got one. The site
publishes the command it resolves for every GPU type it renders a model on
(recommended_command, /<model>/hw/<hw>.json, the default preset baked in):
those are now the layouts, for every model.

The recipe's GPU types restrict the choice only for a model that needs the
recipe's own vLLM image (its kernels were built for them); any other model
keeps every type that fits, cheapest first, gets the recipe's layout where its
GPU type has one, and is told when it has none.
"""
# ruff: noqa: F811  (new_model is a fixture imported from test_default_output)
from __future__ import annotations

import pytest

from recommend_instance import catalog, recipes, vllm_recipes
from recommend_instance.recipes import Layout
from test_default_output import _manifest, _options, dense, new_model  # noqa: F401  (fixture)

MID = "Qwen/Qwen3-8B"


def rendering(hw: str, *flags: str, tp: int = 1, variant: str = "default", strategy: str = "single_node_tp",
              env: dict | None = None) -> dict:
    return {"hardware": hw, "strategy": strategy, "variant": variant, "node_count": 1,
            "argv": ["vllm", "serve", MID, "--tensor-parallel-size", str(tp), "--max-model-len", "32768",
                     "--enable-auto-tool-choice", "--tool-call-parser", "hermes", *flags],
            "env": env or {}}


def doc(by_hardware=("h100",), recommended=None) -> dict:
    rc = recommended or {"hardware": "mi300x", "strategy": "single_node_tp", "variant": "default",
                         "argv": ["vllm", "serve", MID]}
    rc["by_hardware"] = {h: f"/{MID}/hw/{h}.json" for h in by_hardware}
    return {"hf_id": MID, "meta": {"hardware": {"h100": "verified"}}, "recommended_command": rc,
            "model": {"model_id": MID, "base_args": [], "base_env": {}},
            "features": {"tool_calling": {"args": ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]}},
            "opt_in_features": [], "variants": {"default": {}}, "hardware_overrides": {}, "presets": {}}


class TestFromRenderings:
    def test_a_rendering_is_the_gpu_types_layout(self):
        r = vllm_recipes.from_json(doc(), MID, renderings={
            "h100": rendering("h100", "--max-num-seqs", "128", tp=1, env={"VLLM_X": "1"})})
        lay = r.layouts["H100 80GB"]
        assert (lay.tp, lay.dp, lay.extra_args, dict(lay.env)) == (1, 1, ("--max-num-seqs", "128"), {"VLLM_X": "1"})

    def test_the_recommended_command_counts_for_its_hardware(self):
        r = vllm_recipes.from_json(doc(by_hardware=(), recommended=rendering("h200", tp=2)), MID)
        assert r.layouts["H200 141GB"].tp == 2

    @pytest.mark.parametrize("other", [
        rendering("h100", variant="fp8"),                          # another checkpoint's command
        rendering("h100", strategy="multi_node_tp"),               # several nodes
        {"hardware": "h100", "strategy": "single_node_tp", "argv": ["sglang", "serve"]},
    ])
    def test_what_is_not_a_layout(self, other):
        assert vllm_recipes.from_json(doc(), MID, renderings={"h100": other}).layouts == {}

    def test_speculative_flags_stay_with_the_rule(self):
        d = doc()
        spec = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":2}']
        d["features"]["spec_decoding"] = {"args": spec}
        r = vllm_recipes.from_json(d, MID, renderings={"h100": rendering("h100", *spec)})
        assert "--speculative-config" not in r.layouts["H100 80GB"].extra_args
        assert r.speculative == tuple(spec)

    def test_expert_parallelism_from_a_rendering(self):
        r = vllm_recipes.from_json(doc(), MID, renderings={"h100": rendering("h100", "--enable-expert-parallel", tp=8)})
        assert r.expert_parallel is True

    def test_read_from_the_site_for_each_ec2_gpu_type(self, monkeypatch):
        pages = {f"/{MID}.json": doc(by_hardware=("h100", "ascend_910c")),
                 f"/{MID}/hw/h100.json": rendering("h100", tp=1)}
        seen = []
        monkeypatch.setattr(vllm_recipes, "_fetch",
                            lambda url: seen.append(url) or pages.get(url.removeprefix(vllm_recipes.SITE)))
        vllm_recipes.clear_cache()
        r = recipes.recipe_for("Qwen3ForCausalLM", MID)
        assert r.layouts["H100 80GB"].tp == 1
        assert not any("ascend" in u for u in seen)


class TestOnANode:
    def _recipe(self, tp, dp=1, image=""):
        return recipes.Recipe(architecture="X", source="s", checked="d", image=image,
                              layouts={"H100 80GB": Layout(tp=tp, dp=dp)})

    def test_data_parallel_copies_fill_the_node(self):
        lay = recipes.layout_for(self._recipe(2), "H100 80GB", 8)
        assert (lay.tp, lay.dp) == (2, 4)
        assert recipes.layout_for(self._recipe(2), "H100 80GB", 3) is None

    def test_every_type_stays_but_one_the_recipe_marks_unsupported(self):
        # Which one is recommended is choice.choose's: closeness to the
        # recipe's GPUs is a fact there, not a filter.
        opts = [catalog.INSTANCES[0], next(i for i in catalog.INSTANCES if i.gpu == "H100 80GB")]
        assert recipes.drop_unsupported(self._recipe(1), opts, lambda i: i.gpu) == (opts, "")
        from dataclasses import replace
        unsupported = replace(self._recipe(1), unsupported_gpus=(recipes.gpu_name(opts[0].gpu),))
        assert recipes.drop_unsupported(unsupported, opts, lambda i: i.gpu) == (opts[1:], "")
        assert recipes.documented_gpus(self._recipe(1)) == ("h100",)


@pytest.fixture
def site(monkeypatch):
    def serve(pages):
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: pages.get(url.removeprefix(vllm_recipes.SITE)))
        vllm_recipes.clear_cache()
    return serve


class TestNewModel:
    PAGES = {f"/{MID}.json": doc(), f"/{MID}/hw/h100.json": rendering("h100", "--max-num-seqs", "128", tp=1)}

    def test_the_cheapest_type_stays_the_pick_and_says_what_the_recipe_documents(self, site, new_model):
        site(self.PAGES)
        out = new_model([], dense())
        pick = next(r for r in _options(out) if r[0] == "→")
        assert pick[1] != "p5.4xlarge" and "recipe layout" not in pick[-1]
        text = " ".join(w for w in out.split() if w != "│")
        # the pick runs the recipe's engine (1 GPU) on a type it does not
        # document: a fact on the Serving row, not a warning
        assert "Qwen3-8B's recipe, documented for H100" in text and "no documented layout" not in text
        names = _manifest(out)["spec"]["gpuNames"]   # the 1-GPU types that run it (test_manifest_gpu_list.py)
        assert "h100" not in names

    def test_an_engine_the_recipe_does_not_document_is_a_warning(self, site, new_model):
        site({f"/{MID}.json": doc(), f"/{MID}/hw/h100.json": rendering("h100", tp=2)})
        out = new_model([], dense())
        text = " ".join(w for w in out.split() if w != "│")
        assert "⚠ Qwen3-8B's recipe has no documented layout for 1×" in text and "it documents 2× H100 TP2" in text

    def test_on_the_recipes_gpu_its_layout_and_flags(self, site, new_model):
        site(self.PAGES)
        out = new_model(["--instance-type", "p5.4xlarge"], dense())
        pick = next(r for r in _options(out) if r[0] == "→")
        assert "recipe layout" in pick[-1]
        assert _manifest(out)["spec"]["extraArgs"] == ["--max-num-seqs", "128"]

    def test_a_pick_on_the_recipes_gpu_keeps_karpenter_on_it(self, site, new_model):
        site(self.PAGES)
        spec = _manifest(new_model([], dense(), offered=frozenset({"p5.4xlarge", "p5.48xlarge"})))["spec"]
        assert spec["gpuNames"] == ["h100"] and spec["extraArgs"] == ["--max-num-seqs", "128"]

    def test_a_layout_that_does_not_fit_is_not_applied(self, site, new_model):
        # TP1 on H100 for a model that needs more than one H100: the node's own layout.
        pages = {**self.PAGES, f"/{MID}/hw/h100.json": rendering("h100", tp=1)}
        site(pages)
        big = dense(params=60e9)
        spec = _manifest(new_model(["--instance-type", "p5.48xlarge"], big))["spec"]
        assert spec["tensorParallelSize"] == 8 and "dataParallelSize" not in spec
