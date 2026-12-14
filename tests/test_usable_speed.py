"""Users, a speed target and workload presets shape the plan (review, 2026-12-05).

- A plan is usable: cheapest-fit no longer picks an option that gives its
  users less than MIN_USABLE_TOK_S when one that does exists, and --users N
  alone plans a fleet when one instance would serve them below it (before,
  --users 32 gave the one-user plan, and Qwen2.5-72B with 128 users 1.8 tok/s
  each, without a word).
- The per-user speed of a fleet is at its real load (users / replicas).
- A preset fills only what was not given: --workload batch --users 1 is one user.
- Prompt processing (prefill) takes its share of the GPU: long-prompt workloads
  get slower per user than the decode speed alone says.
"""
from __future__ import annotations

import json

import pytest

from recommend_instance import catalog, cli
from recommend_instance.model import ModelSpec
from recommend_instance.scaling import MIN_USABLE_TOK_S, WORKLOAD_PRESETS
from recommend_instance.throughput import per_user_tok_s, step_profile

STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}


def model(params=32.8e9, layers=64, hidden=5120, heads=64, kv=8, mid="org/dense"):
    return ModelSpec(model_id=mid, params=int(params), num_layers=layers, hidden_size=hidden, num_heads=heads,
                     num_kv_heads=kv, head_dim=128, vocab_size=150000, max_position=32768, architecture="X")


@pytest.fixture
def plan(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv, spec):
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: spec)
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "eu-north-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "static catalog"))
        try:
            cli.main([spec.model_id, *argv, "--json"])
        except SystemExit as e:
            if e.code not in (0, None):
                raise AssertionError(capsys.readouterr())
        return json.loads(capsys.readouterr().out)

    return run


def test_the_floor_is_reading_speed():
    assert 8 <= MIN_USABLE_TOK_S <= 15


class TestCheapestUsable:
    def test_one_user_gets_a_usable_speed(self, plan):
        d = plan([], model())
        assert d["recommended"]["per_user_tok_s_at_users"] >= MIN_USABLE_TOK_S

    def test_users_alone_plan_for_a_usable_speed(self, plan):
        d = plan(["--users", "128"], model(params=72.7e9, layers=80, hidden=8192))
        s = (d.get("scaling") or {}).get("recommended")
        per_user = s["estimated_tok_s_per_user"] if s else d["recommended"]["per_user_tok_s_at_users"]
        assert per_user >= MIN_USABLE_TOK_S

    def test_more_users_never_cost_less(self, plan):
        costs = []
        for users in (1, 8, 32, 128, 512):
            d = plan(["--users", str(users)], model(params=7.6e9, layers=28, hidden=3584, heads=28, kv=4))
            s = (d.get("scaling") or {}).get("recommended")
            costs.append(s["fleet_cost_usd_h"] if s else d["recommended"]["price_usd_h"])
        assert costs == sorted(costs)


class TestFleet:
    def test_speed_is_given_at_the_real_load(self, plan):
        d = plan(["--users", "600", "--target-tok-s", "20"],
                 model(params=7.6e9, layers=28, hidden=3584, heads=28, kv=4))
        s = d["scaling"]["recommended"]
        assert s["estimated_tok_s_per_user"] >= 20
        assert s["replicas"] * s["effective_capacity_per_inst"] >= 600


class TestPresets:
    def test_an_explicit_value_wins_over_the_preset(self, plan):
        d = plan(["--workload", "batch", "--users", "1"], model(params=7.6e9, layers=28, hidden=3584, heads=28, kv=4))
        assert d["request"]["users"] == 1

    def test_an_explicit_zero_target_wins(self, plan):
        d = plan(["--workload", "chat", "--target-tok-s", "0"], model(params=7.6e9, layers=28, hidden=3584,
                                                                       heads=28, kv=4))
        assert (d.get("scaling") or {}).get("target_tok_s", 0) == 0

    @pytest.mark.parametrize("name", sorted(WORKLOAD_PRESETS))
    def test_presets_state_their_prompt_and_answer(self, name):
        p = WORKLOAD_PRESETS[name]
        assert p["input_tokens"] > 0 and p["output_tokens"] > 0


def test_prefill_slows_long_prompt_workloads():
    i = next(x for x in catalog.INSTANCES if x.name == "g6e.xlarge")
    m = model(params=7.6e9, layers=28, hidden=3584, heads=28, kv=4)
    short = step_profile(i, m, "bf16", "fp16", context=1024, input_tokens=256, output_tokens=256)
    long_ = step_profile(i, m, "bf16", "fp16", context=1024, input_tokens=16384, output_tokens=256)
    assert per_user_tok_s(0, 32, long_) < 0.85 * per_user_tok_s(0, 32, short)
