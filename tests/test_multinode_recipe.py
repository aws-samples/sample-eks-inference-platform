"""A multi-node group uses the model's multi-node recipe, and says what it documents.

Found 2026-12-08: `new-model Google/gemma-4-26B-A4B-it --nodes 2` warned that
the recipe "documents no multi-node layout", while recipes.vllm.ai offers
multi_node_tp, multi_node_tep and multi_node_dep for it. new-model never read
the site's multi-node strategies. Now:

- the strategies a recipe offers (recommended_command.alternatives, presets,
  compatible_strategies) are read;
- multi_node_tp_pp is MultiNodeEndpoint's own layout (TP inside a node, PP
  across nodes): its rendering for the GPU type gives the flags, environment
  and expert parallelism, and no warning;
- multi_node_tp/tep (TP across every GPU of the group) are followed
  (tensorParallelSize = all GPUs, pipelineParallelSize 1, expertParallel for
  tep) on a type whose EFA carries an all-reduce per layer and when the heads
  split over all the GPUs; the speed estimate counts the all-reduces over
  EFA. Elsewhere their flags are used with the platform's layout, and the
  warning says why;
- multi_node_dep only: data parallel across nodes, which the RGD does not run;
- a GPU type the recipe has no rendering for: the warning names the
  strategies and the GPU types it does document;
- without --instance-type, the cheapest group that runs the recipe's layout
  is picked when some group does; the cheaper, untested group is a Tip.
"""
from __future__ import annotations

import pytest

from recommend_instance import catalog, cli, vllm_recipes
from recommend_instance.model import ModelSpec
from new_model_output import manifest as _show_manifest  # noqa: E402

MODEL_ID = "org/llama-8b"
SITE = vllm_recipes.SITE
STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}


def model() -> ModelSpec:
    # 32 attention heads: an 8-GPU node runs TP8.
    return ModelSpec(model_id=MODEL_ID, params=int(8e9), num_layers=32, hidden_size=4096, num_heads=32,
                     num_kv_heads=8, head_dim=128, vocab_size=128256, max_position=131072,
                     architecture="LlamaForCausalLM")


def base_doc(*strategies: str) -> dict:
    return {
        "hf_id": MODEL_ID, "meta": {"hardware": {"h100": "verified", "h200": "verified"}},
        "recommended_command": {"hardware": "h200", "strategy": "single_node_tp",
                                "alternatives": {s: f"/{MODEL_ID}/strategies/{s}.json" for s in strategies}},
        "model": {"model_id": MODEL_ID, "base_args": ["--trust-remote-code"], "base_env": {}},
        "features": {}, "opt_in_features": [], "variants": {"default": {}}, "hardware_overrides": {}, "presets": {},
    }


def rendering(strategy: str, hardware: str, *flags: str, ep: bool = False) -> dict:
    parallel = (["--tensor-parallel-size", "8", "--pipeline-parallel-size", "2"] if strategy == "multi_node_tp_pp"
                else ["--tensor-parallel-size", "16"])
    head = ["vllm", "serve", MODEL_ID, "--trust-remote-code", *(["--enable-expert-parallel"] if ep else []),
            *parallel, "--nnodes", "2", "--node-rank", "0", "--master-addr", "$HEAD_IP", *flags]
    return {"strategy": strategy, "hardware": hardware, "node_count": 2, "deploy_type": "multi_node",
            "env": {"GLOO_SOCKET_IFNAME": "$IFACE_NAME", "NCCL_SOCKET_IFNAME": "$IFACE_NAME",
                    "VLLM_SOME_TUNING": "1"},
            "head_argv": head}


@pytest.fixture
def site(monkeypatch):
    """Serve `docs` (path -> JSON) as the site; anything else is a 404."""
    def serve(docs: dict[str, dict]):
        monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: docs.get(url.removeprefix(SITE)))
        vllm_recipes.clear_cache()
    return serve


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv):
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: model())
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "us-east-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "static catalog"))
        cli.main([MODEL_ID, "--nodes", "2", *argv, "--show-manifest"])
        return capsys.readouterr().out

    return run


def _spec(out: str) -> dict:
    return _show_manifest(out)["spec"]


def _text(out: str) -> str:
    return " ".join(w for w in out.split() if w != "│")


H100 = ["--instance-type", "p5.48xlarge"]


class TestTpPp:
    """multi_node_tp_pp is the platform's own layout: used as it is."""

    @pytest.fixture(autouse=True)
    def _site(self, site):
        site({f"/{MODEL_ID}.json": base_doc("multi_node_tp_pp", "multi_node_tp"),
              f"/{MODEL_ID}/hw/h100/strategies/multi_node_tp_pp.json":
                  rendering("multi_node_tp_pp", "h100", "--async-scheduling", "--max-num-batched-tokens", "8192",
                            ep=True)})

    def test_its_flags_and_environment_are_applied(self, new_model):
        spec = _spec(new_model(H100))
        assert spec["extraArgs"] == ["--trust-remote-code", "--async-scheduling", "--max-num-batched-tokens", "8192"]
        assert spec["extraEnv"]["VLLM_SOME_TUNING"] == "1"

    def test_the_launchers_own_flags_and_placeholders_are_not(self, new_model):
        spec = _spec(new_model(H100))
        for owned in ("--nnodes", "--node-rank", "--master-addr", "--tensor-parallel-size",
                      "--pipeline-parallel-size", "--enable-expert-parallel"):
            assert owned not in spec["extraArgs"]
        assert not any("$" in v for v in spec["extraEnv"].values())
        assert "NCCL_SOCKET_IFNAME" not in spec["extraEnv"]

    def test_expert_parallelism_comes_from_the_rendering(self, new_model):
        assert _spec(new_model(H100))["expertParallel"] is True

    def test_no_layout_warning(self, new_model):
        text = _text(new_model(H100))
        assert "untested for this model" not in text and "documents no multi-node" not in text


class TestTpAcrossNodes:
    """multi_node_tp/tep: tensor parallel across every GPU of the group, on a
    type whose EFA carries it and when the heads split; else the platform's
    TP x PP layout with the recipe's flags, and a warning that says why."""

    def _serve(self, site, strategy, hardware, ep=False):
        site({f"/{MODEL_ID}.json": base_doc(strategy),
              f"/{MODEL_ID}/hw/{hardware}/strategies/{strategy}.json":
                  rendering(strategy, hardware, "--chat-template", "x.jinja", ep=ep)})

    def test_followed_on_a_high_bandwidth_efa_type(self, site, new_model):
        self._serve(site, "multi_node_tp", "h100")
        out = new_model(H100)
        spec = _spec(out)
        assert (spec["nodes"], spec["gpuCount"], spec["tensorParallelSize"], spec["pipelineParallelSize"]) == \
            (2, 8, 16, 1)
        assert spec["extraArgs"] == ["--trust-remote-code", "--chat-template", "x.jinja"]
        text = _text(out)
        assert "TP16" in text and "PP2" not in text
        assert "every layer's all-reduce crosses EFA" in text

    def test_tep_adds_expert_parallelism(self, site, new_model):
        self._serve(site, "multi_node_tep", "h100", ep=True)
        spec = _spec(new_model(H100))
        assert spec["tensorParallelSize"] == 16 and spec["expertParallel"] is True

    def test_the_estimate_counts_the_network(self, site, new_model):
        from recommend_instance import multinode
        from recommend_instance.throughput import INTER_NODE_TP_LAYER_LATENCY_S, step_profile
        self._serve(site, "multi_node_tp", "h100")
        p5 = next(i for i in catalog.INSTANCES if i.name == "p5.48xlarge")
        opt = multinode.MultiNodeOption(p5, 2, 10.0, 2 * p5.price_usd_h)
        import argparse
        args = argparse.Namespace(extra_arg=None, kv_quant="fp16", quant="bf16", avg_context=1024,
                                  input_tokens=0, output_tokens=0)
        step = multinode.group_step(opt, model(), args)
        inside = step_profile(p5, model(), "bf16", "fp16", tp=16, context=1024)
        assert step.comm_s == pytest.approx(model().num_layers * INTER_NODE_TP_LAYER_LATENCY_S)
        assert step.comm_s > inside.comm_s

    def test_not_on_a_type_whose_efa_is_too_slow(self, site, new_model):
        self._serve(site, "multi_node_tp", "rtx_pro_6000")
        out = new_model(["--instance-type", "g7e.48xlarge"])
        spec = _spec(out)
        assert "tensorParallelSize" not in spec and "pipelineParallelSize" not in spec
        assert spec["extraArgs"] == ["--trust-remote-code", "--chat-template", "x.jinja"]
        text = _text(out)
        assert "g7e.48xlarge's EFA is too slow" in text and "PP2 × TP8" in text

    def test_not_when_the_heads_do_not_split_over_all_gpus(self, site, monkeypatch, capsys):
        # 24 heads: TP8 inside a node works, TP16 across two does not.
        self._serve(site, "multi_node_tp", "h100")
        spec24 = model()
        spec24.num_heads = 24
        monkeypatch.setenv("NO_COLOR", "1")
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: spec24)
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "us-east-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "static catalog"))
        cli.main([MODEL_ID, "--nodes", "2", *H100, "--show-manifest"])
        out = capsys.readouterr().out
        assert "tensorParallelSize" not in _spec(out)
        assert "24 attention heads do not split over 16 GPUs" in _text(out)


class TestWhatTheRecipeDocuments:
    def test_not_on_this_gpu_names_the_strategies_and_where_they_are(self, site, new_model):
        site({f"/{MODEL_ID}.json": base_doc("multi_node_tp", "multi_node_tep", "multi_node_dep")})
        text = _text(new_model(H100))
        assert ("the recipe documents multi_node_dep, multi_node_tep, multi_node_tp, but has no multi-node "
                "rendering for H100 80GB (it has one for H200 141GB)") in text
        assert "documents no multi-node" not in text

    def test_data_parallel_only(self, site, new_model):
        site({f"/{MODEL_ID}.json": base_doc("multi_node_dep")})
        text = _text(new_model(H100))
        assert "documents only multi_node_dep (data parallel across nodes)" in text
        assert "MultiNodeEndpoint does not run" in text

    def test_no_multi_node_strategy(self, site, new_model):
        site({f"/{MODEL_ID}.json": base_doc()})
        assert "the recipe documents no multi-node layout" in _text(new_model(H100))

    def test_no_recipe_no_warning(self, site, new_model):
        site({})
        assert "multi-node layout" not in _text(new_model(H100))


def test_the_strategies_are_read_from_the_recipe():
    doc = base_doc("multi_node_tp", "multi_node_dep")
    doc["presets"] = {"p": {"hardware": "h200", "strategy": "multi_node_tp_pp", "args": []}}
    doc["recommended_command"]["by_hardware"] = {"h200": "/x/hw/h200.json", "h100": "/x/hw/h100.json"}
    r = vllm_recipes.from_json(doc, MODEL_ID)
    assert r.multi_node_strategies == ("multi_node_dep", "multi_node_tp", "multi_node_tp_pp")
    assert r.documented_hardware == ("h100", "h200")
    assert r.rendered_hardware == ("h200", "h100")


class TestPreferTheRecipesLayout:
    """Without --instance-type, a group that runs the recipe's own multi-node
    layout comes before one that does not (choice.choose); the cheaper group
    it passes over is a row of the options table. With no group on the
    recipe's layout the cheapest stays, as before."""

    def _cheapest(self, site, new_model) -> str:
        """The group's type with no recipe at all: the cheapest that fits."""
        site({})
        return _spec(new_model([]))["instanceType"]

    def _serve(self, site, strategy="multi_node_tp_pp", hardware="h100"):
        doc = base_doc(strategy)
        doc["recommended_command"]["by_hardware"] = {"h200": f"/{MODEL_ID}/hw/h200.json",
                                                     hardware: f"/{MODEL_ID}/hw/{hardware}.json"}
        site({f"/{MODEL_ID}.json": doc,
              f"/{MODEL_ID}/hw/{hardware}.json": {"alternatives": {strategy: "x"}},
              f"/{MODEL_ID}/hw/{hardware}/strategies/{strategy}.json": rendering(strategy, hardware)})

    def _rows(self, out: str) -> list[str]:
        return [ln for ln in out.splitlines() if "[" in ln and "nodes]" in ln]

    def test_the_recipes_layout_over_a_cheaper_group(self, site, new_model):
        cheapest = self._cheapest(site, new_model)
        assert cheapest != "p5.48xlarge", "precondition: a cheaper group fits"
        self._serve(site)
        out = new_model([])
        spec = _spec(out)
        assert (spec["instanceType"], spec["nodes"], spec["gpuCount"]) == ("p5.48xlarge", 2, 8)
        pick = next(r for r in self._rows(out) if "[recommended]" in r)
        other = next(r for r in self._rows(out) if f"× {cheapest}" in r)
        assert "[recipe layout]" in pick and "[recipe layout]" not in other
        assert "tested" not in _text(out)

    def test_the_cheaper_group_deploys_as_listed(self, site, new_model):
        self._serve(site)
        row = next(r for r in self._rows(new_model([])) if "[recommended]" not in r)
        nodes, itype = row.lstrip("│ ").split()[0].split("×")[0], row.lstrip("│ ").split()[1]
        again = new_model(["--instance-type", itype])
        assert (str(_spec(again)["nodes"]), _spec(again)["instanceType"]) == (nodes, itype)
        assert "the recommender's own" in _text(again)

    def test_tensor_parallel_across_nodes_counts_as_the_recipes_layout(self, site, new_model):
        self._serve(site, "multi_node_tp")
        spec = _spec(new_model([]))
        assert (spec["instanceType"], spec["tensorParallelSize"], spec["pipelineParallelSize"]) == \
            ("p5.48xlarge", 16, 1)

    def test_json_reports_the_deployed_layout(self, site, new_model):
        import json
        self._serve(site, "multi_node_tp")
        mn = json.loads(new_model(["--json"]))["multinode"]
        assert (mn["instance_type"], mn["tp_degree"], mn["pp_degree"], mn["layout"]) == ("p5.48xlarge", 16, 1, "TP16")

    def test_no_group_runs_it_the_cheapest_stays(self, site, new_model):
        # multi_node_tp rendered only on RTX PRO 6000, whose EFA is too slow
        # for tensor parallel across nodes: nothing to prefer.
        cheapest = self._cheapest(site, new_model)
        self._serve(site, "multi_node_tp", "rtx_pro_6000")
        out = new_model([])
        assert _spec(out)["instanceType"] == cheapest
        text = _text(out)
        assert "the recommender's own" in text and "tested" not in text

    def test_no_multi_node_strategy_the_cheapest_stays(self, site, new_model):
        cheapest = self._cheapest(site, new_model)
        site({f"/{MODEL_ID}.json": base_doc()})
        out = new_model([])
        assert _spec(out)["instanceType"] == cheapest
        assert "runs a layout the recipe does not document" not in _text(out)

def test_a_rendering_is_read_once_whatever_the_node_count(monkeypatch):
    calls = []
    doc = rendering("multi_node_tp_pp", "h100")

    def fetch(url):
        calls.append(url)
        return doc if url.endswith("/hw/h100/strategies/multi_node_tp_pp.json") else None
    monkeypatch.setattr(vllm_recipes, "_fetch", fetch)
    vllm_recipes.clear_cache()
    for nodes in (2, 3, 4):
        assert vllm_recipes.lookup_multi_node(MODEL_ID, "H100 80GB", nodes, default_hardware="h200") is not None
    assert len(calls) == 1
