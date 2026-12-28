"""new-model applies a recipe's speculative decoding where it pays.

Ergo's recipe documents DSpark speculative decoding for every GPU type it
covers: a 3.24B draft model (6.5 GB) proposes 8 tokens, Ergo checks them in
one step and keeps the ones it would have produced (the output does not
change). new-model left it out, its draft not being in the sizing. Measured on
Ergo, 8 x H200, 12 cores, with no other traffic (Stockholm, 2026-12-06), per
user, direct:

    users        1      8     32     64
    without   56.6   49.4   35.9   28.6
    with     122.7   75.9   45.4   31.7

about 2 of every 8 drafted tokens accepted: a gain at every load measured,
largest for one user. (A first run, overlapped by an agent's 830k-token
requests, had shown a loss from 32 users up.) So new-model turns it on up to
SPECULATIVE_MAX_USERS, the measured range (--speculative on|off overrides),
counts the draft's weights in the GPU memory, and shows the measured gain in
the speed it estimates.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from recommend_instance import catalog, cli, recipes, speculative, vllm_recipes
from test_recommender_flags_honoured import _manifest, ergo, llama

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "vllm_recipes"
STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}
DSPARK = ('{"method":"dspark","model":"Amazon-FMR/Ergo-dspark","num_speculative_tokens":8,'
          '"attention_backend":"FLASH_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block"}')


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv, spec):
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: spec)
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "us-east-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "static catalog"))
        try:
            code = cli.main([spec.model_id, *argv, "--show-manifest"])
        except SystemExit as e:
            out, err = capsys.readouterr()
            return (e.code, out, err) if isinstance(e.code, int) else (1, out, err + str(e.code))
        out, err = capsys.readouterr()
        return code, out, err

    return run


def speed(out: str) -> float:
    line = next(ln for ln in out.splitlines() if "Speed" in ln and "tok/s" in ln)
    return float(line.split("~", 1)[1].split()[0])


class TestRule:
    def test_drafted_and_accepted_tokens(self):
        r = recipes.recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo")
        assert speculative.drafted_tokens(r.speculative) == 8
        assert speculative.accepted(r) == pytest.approx(1.93)      # measured, stated by the recipe

    def test_measured_drafts_and_the_default(self):
        eagle = recipes.Recipe(architecture="x", source="", checked="", speculative=(
            "--speculative-config", '{"method":"eagle3","model":"nvidia/gpt-oss-120b-Eagle3-v3","num_speculative_tokens":7}'))
        other = recipes.Recipe(architecture="x", source="", checked="", speculative=(
            "--speculative-config", '{"method":"eagle3","model":"org/unmeasured","num_speculative_tokens":4}'))
        assert speculative.accepted(eagle) == pytest.approx(1.53) and speculative.is_measured(eagle)
        assert speculative.accepted(other) == speculative.ACCEPTED_DEFAULT and not speculative.is_measured(other)

    def test_a_recipe_without_a_measurement_assumes_ergos_and_never_more_than_it_drafts(self):
        mtp = recipes.Recipe(architecture="x", source="", checked="",
                             speculative=("--speculative-config", '{"method":"mtp","num_speculative_tokens":1}'))
        assert speculative.accepted(mtp) == 1

    def test_the_gain_comes_from_the_models_own_step_and_shrinks_with_load(self):
        """The step checks 1 + drafted tokens per sequence: experts and compute
        grow with them, so the gain is largest for one user (Ergo: 2.17x
        measured at 1 user, 1.11x at 64)."""
        from recommend_instance import throughput as th
        from test_recommender_validation import spec
        m = spec("Amazon-FMR/Ergo")
        inst = next(i for i in catalog.INSTANCES if i.name == "p5e.48xlarge")
        plain = th.step_profile(inst, m, "mxfp4", "fp16", tp=4, dp=2, context=1024, expert_parallel=True)
        drafted = th.with_speculative(plain, 8, 1.93)
        gain = {u: th.per_user_tok_s(0, u, drafted) / th.per_user_tok_s(0, u, plain) for u in (1, 8, 32, 64)}
        assert gain[64] < 0.75 * gain[1]
        # measured (us-west-2, H200): 1.98x at one user, 1.53x at 8 (the model says ~2.1), 1.10x at 64
        assert gain[1] == pytest.approx(1.98, rel=0.30) and gain[64] == pytest.approx(1.10, rel=0.30)

    @pytest.mark.parametrize("mode, on", [("auto", True), ("on", True), ("off", False)])
    def test_a_candidate_unless_off(self, mode, on):
        # whatever the load: whether it pays at that load is pays()' decision
        assert speculative.enabled(recipes.recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo"), mode) is on

    @pytest.mark.parametrize("mode, with_spec, without, used", [
        ("auto", 110, 100, True), ("auto", 104, 100, False), ("auto", 46, 91, False),   # gpt-oss + Eagle3, 64 users
        ("on", 46, 91, True), ("off", 300, 100, False)])
    def test_it_is_used_where_the_step_model_expects_a_gain(self, mode, with_spec, without, used):
        assert speculative.pays(mode, with_spec, without) is used

    def test_a_recipe_without_it(self):
        assert speculative.enabled(None, "on") is False


class TestRecipes:
    def test_ergos_recipe_from_the_site(self):
        r = recipes.recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo")
        # The official build rejects --draft-kv-pool (its saved probe): left out.
        assert r.speculative == ("--speculative-config", DSPARK)

    def test_from_the_site(self):
        doc = json.loads((FIXTURES / "Amazon-FMR__Ergo.json").read_text(encoding="utf-8"))
        r = vllm_recipes.from_json(doc, "Amazon-FMR/Ergo")
        assert r.speculative[0] == "--speculative-config" and "--draft-kv-pool" in r.speculative
        assert speculative.draft_model(r.speculative) == "Amazon-FMR/Ergo-dspark"
        everything = r.extra_args + tuple(a for v in r.gpu_args.values() for a in v)
        assert "--speculative-config" not in everything, "only through the rule, never always"

    @pytest.mark.parametrize("bad", ["not json", '{"num_speculative_tokens": 4}', '{"method": "x", "model": "../../etc"}',
                                     '["a"]', '{"method": "x", "k": "$(rm -rf /)"}'])
    def test_a_malformed_speculative_config_is_refused(self, bad):
        with pytest.raises(ValueError):
            speculative.checked(("--speculative-config", bad))

    def test_a_draft_without_a_method_is_accepted(self):
        # vLLM infers the method from the draft model (the Gemma 4 recipes).
        flags = ("--speculative-config", '{"model": "a/b", "num_speculative_tokens": 4}')
        assert speculative.checked(flags) == flags


    def test_mtp_needs_no_draft_model(self):
        doc = json.loads((FIXTURES / "Qwen__Qwen4-35B-A3B.json").read_text(encoding="utf-8"))
        r = vllm_recipes.from_json(doc, "Qwen/Qwen4-35B-A3B")
        assert '"method":"mtp"' in r.speculative[1] and speculative.draft_model(r.speculative) == ""


class TestManifest:
    def test_one_user_gets_it(self, new_model):
        code, out, err = new_model(["--instance-type", "p5en.48xlarge"], ergo())
        assert code == 0, out + err
        args = _manifest(out)["spec"]["extraArgs"]
        assert args[args.index("--speculative-config") + 1] == DSPARK and "--draft-kv-pool" not in args

    @pytest.mark.parametrize("users", [1, 64, 512])
    def test_the_manifest_and_the_note_agree(self, new_model, users):
        """Used or not, depending on the step model's gain at these users: the
        flags are there exactly when the note says the speed includes it."""
        code, out, err = new_model(["--instance-type", "p5en.48xlarge", "--users", str(users)], ergo())
        assert code == 0, out + err
        flags = "--speculative-config" in _manifest(out)["spec"].get("extraArgs", [])
        assert flags == ("speculative decoding" in " ".join(out.split("workloads/")[0].split()))
        _, out, _ = new_model(["--instance-type", "p5en.48xlarge", "--users", str(users), "--verbose"], ergo())
        text = " ".join(w for w in out.split() if w != "│")
        assert flags == ("drafted tokens per step" in text) and flags != ("expects no gain" in text)

    @pytest.mark.parametrize("mode, present", [("off", False), ("on", True)])
    def test_the_flag_overrides(self, new_model, mode, present):
        code, out, err = new_model(["--instance-type", "p5en.48xlarge", "--users", "128", "--speculative", mode]
                                   if mode == "on" else ["--instance-type", "p5en.48xlarge", "--speculative", mode],
                                   ergo())
        assert code == 0, out + err
        assert ("--speculative-config" in _manifest(out)["spec"].get("extraArgs", [])) is present

    def test_the_speed_shows_the_gain(self, new_model):
        _, on, _ = new_model(["--instance-type", "p5en.48xlarge"], ergo())
        _, off, _ = new_model(["--instance-type", "p5en.48xlarge", "--speculative", "off"], ergo())
        assert speed(on) / speed(off) > 1.5          # the box and the table carry the same speed
        assert "speculative decoding with Amazon-FMR/Ergo-dspark" in " ".join(w for w in on.split() if w != "│")
        _, on, _ = new_model(["--instance-type", "p5en.48xlarge", "--verbose"], ergo())
        assert "drafted tokens per step" in " ".join(w for w in on.split() if w != "│")

    def test_a_model_without_a_draft_is_unchanged(self, new_model):
        code, out, err = new_model([], llama(8e9))
        assert code == 0, out + err
        assert "--speculative-config" not in _manifest(out)["spec"].get("extraArgs", [])


def test_the_draft_counts_in_the_gpu_memory():
    from recommend_instance.vram import estimate_vram
    m = ergo()
    base = estimate_vram(m, "mxfp4", "fp16", 8192, 1, 1)
    with_draft = speculative.with_draft(base, 6.05)
    assert with_draft.total_gb == pytest.approx(base.total_gb + 6.05)   # GiB, as the estimate


class TestMeasuredMtp:
    """MTP drafts with the model's own layers (no draft model): its acceptance
    is the model's. Measured on bench (2026-12-19, vLLM's spec_decode counters,
    3 drafted): NemoChonk-Nano 0.77, NemoChonk-Flash 1.26; the default
    assumed 1.5, and Nano's estimate came out 2.3x the measured speed."""

    @staticmethod
    def _mtp(page: str):
        from recommend_instance import recipes
        return recipes.Recipe(architecture="NemoChonkForCausalLM", source=f"https://recipes.vllm.ai/{page}",
                              checked="", speculative=("--speculative-config",
                                                       '{"method":"mtp","num_speculative_tokens":3}'))

    def test_the_models_own_measurement(self):
        from recommend_instance import speculative as sp
        assert sp.accepted(self._mtp("mistralai/NemoChonk-Nano-95B-A7B-Preview")) == 0.77
        assert sp.accepted(self._mtp("mistralai/NemoChonk-Flash-422B-A24B-Preview")) == 1.26
        assert sp.is_measured(self._mtp("mistralai/NemoChonk-Nano-95B-A7B-Preview"))

    def test_another_models_mtp_keeps_the_default(self):
        from recommend_instance import speculative as sp
        r = self._mtp("org/other")
        assert sp.accepted(r) == sp.ACCEPTED_DEFAULT and not sp.is_measured(r)
