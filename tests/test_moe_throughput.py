"""The recommender's throughput follows the deployed layout, and MoE load.

Measured on Amazon-FMR/Ergo, 8x H200 (p5e), TP4 x DP2, with 12 cores, direct,
no other traffic, 2026-12-06: 56.6 / 49.4 / 35.9 / 28.6 tok/s per user at
1 / 8 / 32 / 64 users. (An earlier run, 2026-12-03, was CPU-throttled and
shared its GPUs.) The estimate comes from the step model (throughput.
step_profile) on the layout the manifest deploys.
"""
from __future__ import annotations

import dataclasses

from recommend_instance import catalog, throughput
from recommend_instance.model import ModelSpec

MEASURED = {1: 56.6, 8: 49.4, 32: 35.9, 64: 28.6}      # 12 cores, direct, clean, 2026-12-06


def test_data_parallel_engines_share_the_load():
    moe = ModelSpec(model_id="org/moe", params=int(30e9), num_layers=48, hidden_size=2048, num_heads=32,
                    num_kv_heads=4, head_dim=128, vocab_size=151936, max_position=32768, is_moe=True,
                    num_experts=128, active_experts=8, active_params=int(3e9), expert_params=int(28e9))
    h200 = next(i for i in catalog.INSTANCES if i.name == "p5e.48xlarge")
    one = throughput.step_profile(h200, moe, "bf16", tp=4)
    two = dataclasses.replace(one, dp=2)
    assert throughput.per_user_tok_s(0, 16, two) > throughput.per_user_tok_s(0, 16, one)


def test_without_a_step_the_single_stream_is_all_there_is():
    assert throughput.per_user_tok_s(42.0, 64) == 42.0


def test_ergo_on_h200_is_estimated_within_the_stated_band(monkeypatch, capsys):
    # The recommender's own --users estimates, from the layout it deploys.
    import json

    from recommend_instance import cli
    from test_recipe_gpu_types import STOCKHOLM, ergo
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)
    monkeypatch.setattr(cli, "fetch_model", lambda *_: ergo())
    monkeypatch.setattr(cli, "detect_region", lambda e: e or "eu-north-1")
    monkeypatch.setattr(cli, "resolve_prices", lambda *_: ({i.name: i.price_usd_h for i in catalog.INSTANCES}, "s"))
    monkeypatch.setattr(cli, "resolve_offerings", lambda *_: STOCKHOLM)
    for users, measured in MEASURED.items():
        cli.main(["Amazon-FMR/Ergo", "--instance-type", "p5e.48xlarge", "--users", str(users),
                  "--speculative", "off", "--json"])       # measured without the draft
        opts = json.loads(capsys.readouterr().out)["options"]
        est = next(o for o in opts if o["instance"] == "p5e.48xlarge")["per_user_tok_s_at_users"]
        assert measured * 0.70 <= est <= measured * 1.30, (users, est, measured)   # in-sample, as the validation
