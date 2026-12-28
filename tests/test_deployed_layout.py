"""One deployed layout, used everywhere; users = what the deployment runs at once.

Found 2026-12-07: for Ergo on p5e.48xlarge the table said TP=8 while the
manifest deployed the recipe's TP4 x DP2 (the banner said "2 engines of 4
GPUs"). And the users estimate ("up to ~172 at 10 tok/s or more each") ignored
vLLM's --max-num-seqs: Ergo's recipe passes 32 per data-parallel rank on H200
(x2 = 64) and 64 on B300. Measured (us-west-2, 2026-12-06, Ergo + DSpark on
p5e): past 64 users each answer stays at ~31-32 tok/s and the rest queue
(blog/data/bench-us-west-2/RESULTS.md, "More users than the batch holds").

layout.deployed_layout() is the one answer: the pick, every table row, the
JSON, the manifest and the speed come from it.

Since 2026-12-16 a GPU's layout is the command its page on the site renders
(Ergo on H200: TP8). A GPU without a page uses its preset (Ergo's H200 preset:
TP4 x DP2, --max-num-seqs 32). These tests hide the H200 page so H200 keeps
that data-parallel layout: what they check is how a recipe's layout reaches
every output, whatever the GPU.
"""
from __future__ import annotations

import json
import re

import pytest

from recommend_instance import catalog, cli
from recommend_instance import throughput as th
from recommend_instance.layout import Deployed, deployed_layout, per_gpu_need_gb, weights_per_gpu_gb
from recommend_instance.model import ModelSpec
from recommend_instance import speculative
from recommend_instance.recipes import recipe_for
from recommend_instance.recommend import find_options
from recommend_instance.scaling import _max_concurrency_for_option
from recommend_instance.vram import estimate_vram
from test_recipe_gpu_types import ergo
from new_model_output import manifest as _show_manifest  # noqa: E402

STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}
INSTANCE = {i.name: i for i in catalog.INSTANCES}
EVERYWHERE = frozenset(i.name for i in catalog.INSTANCES)


@pytest.fixture(autouse=True)
def _h200_without_its_page(monkeypatch):
    from recommend_instance import vllm_recipes
    site = vllm_recipes._fetch
    monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: None if url.endswith("/hw/h200.json") else site(url))
    vllm_recipes.clear_cache()


def _ergo_recipe():
    """Ergo's recipe from the site (the saved pages, conftest)."""
    return recipe_for(ergo().architecture, ergo().model_id)


def qwen7b() -> ModelSpec:
    return ModelSpec(model_id="org/qwen7b", params=int(7.6e9), num_layers=28, hidden_size=3584, num_heads=28,
                     num_kv_heads=4, head_dim=128, vocab_size=150000, max_position=32768,
                     architecture="Qwen2ForCausalLM")


def _option(spec, name, quant="mxfp4"):
    vram = estimate_vram(spec, quant, "fp16", 8192, 1, 1, avg_context_len=1024)
    opts = find_options(total_need_gb=vram.total_gb, num_heads=spec.num_heads, tp_pin=None, require_in_cluster=False,
                        safety_margin=0.1, prices=STATIC_PRICES, max_price=1e9, model=spec, weight_q=quant)
    return next(o for o in opts if o.instance.name == name), vram


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv, spec, offered=EVERYWHERE):
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: spec)
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "us-west-2")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "static catalog"))
        monkeypatch.setattr(cli, "resolve_offerings", lambda *_: offered)
        try:
            cli.main([spec.model_id, *argv, "--show-manifest"])
        except SystemExit as e:
            assert e.code in (0, None), capsys.readouterr()
        return capsys.readouterr().out

    return run


def _manifest(out: str) -> dict:
    return _show_manifest(out)


class TestTheLayout:
    def test_ergo_on_h200_is_the_recipes_tp4_dp2(self):
        o, _ = _option(ergo(), "p5e.48xlarge")
        lay = deployed_layout(o, _ergo_recipe())
        assert (lay.tp, lay.dp, lay.pp, lay.label) == (4, 2, 1, "TP4 × DP2")
        assert (lay.max_seqs, lay.max_concurrent, lay.max_seqs_source) == (32, 64, "the recipe")

    def test_ergo_on_b300_is_tp8_with_64_sequences(self):
        o, _ = _option(ergo(), "p6-b300.48xlarge")
        lay = deployed_layout(o, _ergo_recipe())
        assert (lay.label, lay.max_seqs, lay.max_concurrent) == ("TP8", 64, 64)
        assert lay.kv_quant == "fp8", "the B300 layout passes --kv-cache-dtype fp8"

    def test_it_is_idempotent(self):
        o, vram = _option(ergo(), "p5e.48xlarge")
        from recommend_instance.recommend import apply_deployed_layouts
        (applied,) = apply_deployed_layouts([o], _ergo_recipe(), ergo(), "mxfp4", "fp16", 1, vram=vram)
        assert deployed_layout(applied, _ergo_recipe()) == applied.layout == deployed_layout(o, _ergo_recipe())
        assert applied.total_gpus == 8 and applied.parallelism_label == "TP4 × DP2"

    def test_without_a_recipe_vllms_own_limit(self):
        o, _ = _option(qwen7b(), "g6e.2xlarge", "bf16")
        lay = deployed_layout(o, None)
        assert (lay.label, lay.max_seqs, lay.max_seqs_source) == ("1 GPU", th.max_num_seqs(o.instance), "vLLM's default")

    def test_an_extra_arg_wins_over_the_recipe(self):
        o, _ = _option(ergo(), "p5e.48xlarge")
        for given in (["--max-num-seqs", "16"], ["--max-num-seqs=16"]):
            lay = deployed_layout(o, _ergo_recipe(), user_args=given)
            assert (lay.max_seqs, lay.max_concurrent, lay.max_seqs_source) == (16, 32, "--extra-arg")

    def test_the_serving_kinds_set_no_limit_of_their_own(self):
        # So without a flag vLLM's default is what runs (throughput.max_num_seqs).
        from pathlib import Path
        kro = Path(__file__).resolve().parents[1] / "platform/config/kro"
        assert not any("max-num-seqs" in p.read_text() for p in kro.glob("*.yaml"))


class TestMemoryPerGpu:
    def test_data_parallel_engines_hold_their_own_non_expert_weights(self):
        spec = ergo()
        tp8, dp2 = Deployed(tp=8), Deployed(tp=4, dp=2)
        assert weights_per_gpu_gb(600, spec, dp2, True) > weights_per_gpu_gb(600, spec, tp8, True)
        # Without expert parallelism each engine holds all the weights.
        assert weights_per_gpu_gb(600, spec, dp2, False) == pytest.approx(600 / 4)

    def test_the_table_shows_the_layouts_memory(self, new_model):
        d = json.loads(new_model(["--json"], ergo()))
        h200 = next(o for o in d["options"] if o["instance"] == "p5e.48xlarge")
        vram = d["vram_gb"]
        want = per_gpu_need_gb(vram["total"], vram["weights"], ergo(), Deployed(tp=4, dp=2), True)
        assert h200["per_gpu_need_gb"] == pytest.approx(want, abs=0.01)


class TestEverywhere:
    def test_json_carries_the_deployed_layout(self, new_model):
        d = json.loads(new_model(["--json"], ergo()))
        rec = d["recommended"]
        assert (rec["instance"], rec["tp_degree"], rec["dp_degree"], rec["layout"]) == \
            ("p5e.48xlarge", 4, 2, "TP4 × DP2")
        assert rec["total_gpus"] == 8 and rec["max_concurrent_seqs"] == 64
        b300 = next(o for o in d["options"] if o["instance"] == "p6-b300.48xlarge")
        assert (b300["tp_degree"], b300["dp_degree"], b300["layout"], b300["max_concurrent_seqs"]) == (8, 1, "TP8", 64)

    def test_the_manifest_and_the_pick_agree(self, new_model):
        out = new_model([], ergo())
        spec = _manifest(out)["spec"]
        assert (spec["gpuCount"], spec["tensorParallelSize"], spec["dataParallelSize"]) == (8, 4, 2)
        pick = next(ln for ln in out.splitlines() if ln.startswith("│  ✓ "))
        assert "p5e.48xlarge" in pick and "TP4 × DP2" in pick
        assert "TP=8" not in out and "TP8 " not in pick

    def test_every_row_shows_its_own_gpus_layout(self, new_model):
        out = new_model([], ergo())
        row = next(ln for ln in out.splitlines() if ln.lstrip("│ ").startswith("p6-b300.48xlarge"))
        assert re.search(r"\bTP8\b", row) and "DP" not in row

    @pytest.mark.parametrize("name, tp, dp, kv", [("p5e.48xlarge", 4, 2, "fp16"), ("p6-b300.48xlarge", 8, 1, "fp8")])
    def test_the_speed_is_the_layouts(self, new_model, name, tp, dp, kv):
        d = json.loads(new_model(["--json"], ergo()))
        o = next(o for o in d["options"] if o["instance"] == name)
        p = th.step_profile(INSTANCE[name], ergo(), "mxfp4", kv, tp=tp, dp=dp, context=1024, expert_parallel=True,
                            input_tokens=768, output_tokens=256)
        if o["speculative"]:
            # the DSpark draft (6.5 GB, conftest) runs one pass per step
            r = _ergo_recipe()
            p = th.with_speculative(p, 8, speculative.accepted(r), draft_bytes=6_500_000_000,
                                    passes=speculative.draft_passes(r.speculative))
        assert o["per_user_tok_s_at_users"] == pytest.approx(th.per_user_tok_s(0, 1, p), abs=0.1)


class TestUsersAtOnce:
    def test_ergo_runs_64_at_once_on_h200(self, new_model):
        d = json.loads(new_model(["--json"], ergo()))
        assert d["recommended"]["max_concurrent_seqs"] == 64

    def test_the_capacity_is_capped_by_max_num_seqs(self):
        from recommend_instance.recommend import apply_deployed_layouts
        o, vram = _option(ergo(), "p5e.48xlarge")
        (applied,) = apply_deployed_layouts([o], _ergo_recipe(), ergo(), "mxfp4", "fp16", 1, vram=vram)
        assert _max_concurrency_for_option(applied, vram, 0.1) <= 64

    def test_the_summary_names_no_most_users(self, new_model):
        # the most a replica runs at once sizes fleets; the output gives one
        # user's speed and the load asked for (--users), not a maximum
        out = " ".join(w for w in new_model([], ergo()).split() if w != "│")
        assert "Speed ~89 tok/s for one user (estimated, ±35%) Context" in out
        assert "(max" not in out and "each for up to" not in out

    def test_a_fleet_is_sized_on_the_cap(self, new_model):
        # On B300, the recipe's GPU here (no H200 page): unpinned, one B200 at
        # $114/h now beats four B300 at $570/h (choice._pins_own_gpus).
        d = json.loads(new_model(["--json", "--users", "200", "--instance-type", "p6-b300.48xlarge"], ergo()))
        s = d["scaling"]["recommended"]
        assert s["max_concurrency_per_instance"] <= s["max_concurrent_seqs"] == 64
        assert s["replicas"] * s["effective_capacity_per_inst"] >= 200

    def test_users_beyond_the_cap_queue(self):
        # The step model: a running answer's speed stops falling past the cap;
        # the per-user figure counts the queued users' share of the time.
        p = th.step_profile(INSTANCE["p5e.48xlarge"], ergo(), "mxfp4", tp=4, dp=2, context=1024,
                            expert_parallel=True)
        from dataclasses import replace
        p = replace(p, max_seqs=32)
        assert th.step_time(p, 64) == th.step_time(p, 32)
