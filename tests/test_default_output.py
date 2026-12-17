"""new-model's default output: short, the same shape on every path, every
number from the source --verbose and the manifest use (2026-12-07), laid out
in sections with a rail on the left and copyable commands outside them
(2026-12-08).

    <model> · <params> · <precision> · <window>
    ┌─ Recommendation  for <load> ───
    │  ✓ <pick> · <GPUs> · <layout> · <price>
    │    Speed / Context / Serving / Weights, then ⚠ lines only to act on
    └───
    ┌─ Options  <n> fit · tok/s for one user ───
    │     Instance ... $/hr  $/mo   (cheapest first)
    │  →  <pick>                    [recommended]
    └───
    › tips: the other tiers, how to size for a load, a cheaper checkpoint
    Summary: <pick> · <price> · <speed> · <n> warnings
    deploy  ./platformctl new-model ... --deploy
            --show-manifest ... · --verbose ...
"""
from __future__ import annotations

import argparse
import re

import pytest
import yaml

from recommend_instance import bedrock, catalog, cli
from recommend_instance.decision import context_tokens
from recommend_instance.model import ModelSpec
from recommend_instance.throughput import SPEED_UNCERTAINTY
from test_recipe_gpu_types import ergo

STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}
EVERYWHERE = frozenset(i.name for i in catalog.INSTANCES)
ROWS = ("Speed", "Context", "Serving", "Weights")


def dense(params=8.2e9, mid="Qwen/Qwen3-8B", window=40960, **kw) -> ModelSpec:
    return ModelSpec(model_id=mid, params=int(params), num_layers=36, hidden_size=4096, num_heads=32,
                     num_kv_heads=8, head_dim=128, vocab_size=151936, max_position=window,
                     architecture="Qwen3ForCausalLM", **kw)


def _runner(monkeypatch, capsys, extra: tuple[str, ...]):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv, spec, offered=EVERYWHERE):
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: spec)
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "us-west-2")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "cache (us-west-2)"))
        monkeypatch.setattr(cli, "resolve_offerings", lambda *_: offered)
        try:
            cli.main([spec.model_id, *argv, *extra])
        except SystemExit as e:
            assert e.code in (0, None), capsys.readouterr()
        return capsys.readouterr().out

    return run


@pytest.fixture
def new_model(monkeypatch, capsys):
    """new-model's output with its manifest (--show-manifest), which most
    tests read."""
    return _runner(monkeypatch, capsys, ("--show-manifest",))


@pytest.fixture
def default_output(monkeypatch, capsys):
    """new-model's output exactly as a plain run prints it."""
    return _runner(monkeypatch, capsys, ())


RAIL = "│  "


def _plain(out: str) -> list[str]:
    """The lines with a section's rail taken off."""
    return [ln[len(RAIL):] if ln.startswith(RAIL) else ("" if ln == "│" else ln) for ln in out.splitlines()]


def _manifest(out: str) -> dict:
    """The manifest --show-manifest prints between two rules."""
    lines = out.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("── workloads/"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("────"))
    return yaml.safe_load("\n".join(lines[start + 1:end]))


def _row(out: str, label: str) -> str:
    """A detail row under the pick, its continuation lines joined."""
    lines = _plain(out)
    i = next(i for i, ln in enumerate(lines) if ln.startswith(f"  {label}"))
    text = [lines[i][2 + 9:]]
    for ln in lines[i + 1:]:
        if not ln.startswith(" " * 11) or ln.strip().startswith("⚠"):
            break
        text.append(ln.strip())
    return " ".join(t.strip() for t in text)


def _pick(out: str) -> str:
    return next(ln for ln in _plain(out) if ln.startswith("✓ "))


def _section(out: str, title: str) -> list[str]:
    """The lines inside a section, rail taken off."""
    lines = out.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(f"┌─ {title}"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("└"))
    return _plain("\n".join(lines[start + 1:end]))


class TestShape:
    def test_the_sections_come_in_order_and_the_command_last(self, default_output):
        out = default_output([], ergo())
        lines = out.splitlines()
        assert lines[1].startswith("Amazon-FMR/Ergo · ")
        assert lines[3].startswith("┌─ Recommendation  for one user ")
        inside = _section(out, "Recommendation")
        assert inside[0].startswith("✓ p5e.48xlarge · ")
        order = [next(i for i, ln in enumerate(inside) if ln.startswith(f"  {r}")) for r in ROWS]
        assert order == sorted(order)
        top = [i for i, ln in enumerate(lines) if ln.startswith("┌─ ")]
        assert [lines[i].split()[1] for i in top] == ["Recommendation", "Options"]
        summary = next(i for i, ln in enumerate(lines) if ln.startswith("Summary: "))
        assert summary > top[-1]
        deploy = next(i for i, ln in enumerate(lines) if ln.startswith("deploy  "))
        assert lines[deploy].startswith("deploy  ./platformctl new-model Amazon-FMR/Ergo") and lines[deploy].endswith("--deploy")
        assert "--show-manifest" in lines[deploy + 1] and "--verbose" in lines[deploy + 1]
        # then only the note that the deploy does not pin the type (placement_note): no other command
        assert " ".join(lines[deploy + 2:]).split().count("./platformctl") == 0
        assert "does not pin p5e.48xlarge" in " ".join(lines[deploy + 2:])

    def test_the_manifest_is_not_printed_unless_asked(self, default_output):
        out = default_output([], ergo())
        assert "apiVersion:" not in out
        shown = default_output(["--show-manifest"], ergo())
        assert _manifest(shown)["kind"] == "VLLMEndpoint"
        deploy = next(ln for ln in shown.splitlines() if ln.startswith("deploy  "))
        assert "--show-manifest" not in deploy, "the deploy command must not carry --show-manifest"
        assert "--show-manifest prints" not in shown.splitlines()[-1]

    def test_copied_lines_carry_no_rail(self, new_model):
        """The deploy command, the tips' commands and the manifest: what is
        copied whole sits outside the sections."""
        out = new_model(["--show-manifest"], ergo())
        lines = out.splitlines()
        first = next(i for i, ln in enumerate(lines) if ln.startswith("── workloads/"))
        assert all(not ln.startswith("│") for ln in lines[first:])
        assert all(not ln.startswith("│") for ln in lines if ln.lstrip().startswith("./platformctl "))

    def test_a_command_in_a_tip_is_never_wrapped(self, default_output):
        lines = default_output([], ergo()).splitlines()
        cmd = next(ln for ln in lines if "--tier llm-d" in ln)
        assert cmd.strip() == "./platformctl new-model Amazon-FMR/Ergo --tier llm-d --min-replicas 0"

    def test_it_is_short(self, default_output):
        # five option rows and the three-line placement note at most
        out = default_output([], ergo())
        assert len(out.splitlines()) <= 34, out

    def test_the_estimate_band_is_stated_once(self, new_model):
        out = new_model([], ergo())
        assert out.count(f"±{SPEED_UNCERTAINTY:.0%}") == 1

    @pytest.mark.parametrize("gone", ["Why:", "┌─ Model", "GPU memory it needs", "Mixture of experts",
                                      "┌─ Serving", "estimates ±35%: validate"])
    def test_the_detail_is_in_verbose(self, default_output, gone):
        assert gone not in default_output([], ergo())
        assert gone in default_output(["--verbose"], ergo())

    def test_verbose_prints_the_manifest_once(self, default_output):
        out = default_output(["--verbose"], ergo())
        assert out.count("apiVersion: kro.run/v1alpha1") == 1
        assert "<<'EOF'" not in out

    def test_verbose_uses_the_same_sections(self, default_output):
        out = default_output(["--verbose"], ergo())
        titles = [ln.split()[1] for ln in out.splitlines() if ln.startswith("┌─ ")]
        assert titles == ["Recommendation", "Model", "Options", "Serving"]
        assert " -> " not in out and "(checked " not in out
        deploy = next(ln for ln in out.splitlines() if ln.startswith("deploy  "))
        assert "--verbose" not in deploy, "a display flag is not part of the deploy command"

    def test_verbose_shows_the_same_manifest(self, new_model):
        assert _manifest(new_model(["--show-manifest"], ergo())) == _manifest(new_model(["--verbose"], ergo()))

    def test_with_deploy_the_deploy_itself_follows(self, new_model, monkeypatch):
        from recommend_instance import gitops
        calls = []
        monkeypatch.setattr(gitops, "deploy_model", lambda *a, **k: calls.append(a) or 0)
        out = new_model(["--deploy"], ergo())
        assert calls and "Summary: " in out and "deploy  ./platformctl" not in out
        assert "── workloads/" not in out, "--deploy shows the manifest itself, once"


class TestTips:
    def test_how_to_size_for_a_load(self, new_model):
        assert "--users N --target-tok-s T" in new_model([], dense())

    def test_users_without_a_speed(self, new_model):
        out = new_model(["--users", "8"], dense())
        assert "--users N" not in out and "--target-tok-s T" in out

    @pytest.mark.parametrize("argv", [["--users", "8", "--target-tok-s", "30"], ["--target-tok-s", "30"],
                                      ["--workload", "chat"]])
    def test_no_sizing_tip_once_the_load_is_said(self, new_model, argv):
        out = new_model(argv, dense())
        assert "--users N" not in out


def _options(out: str) -> list[list[str]]:
    """The options table's rows, split into cells (the → marker kept)."""
    inside = _section(out, "Options")
    return [re.split(r"\s{2,}", ln.strip()) for ln in inside[1:] if ln.strip()]


class TestOptionsTable:
    def test_the_pick_is_in_the_table_and_marked(self, new_model):
        rows = _options(new_model([], dense()))
        picked = [r for r in rows if r[0] == "→"]
        assert len(picked) == 1 and picked[0][-1] == "[recommended]"
        assert picked[0][1] == _pick(new_model([], dense())).split()[1]

    @pytest.mark.parametrize("argv", [[], ["--users", "400", "--target-tok-s", "20"]])
    def test_rows_are_sorted_by_price(self, new_model, argv):
        rows = _options(new_model(argv, dense()))
        hourly = [float(next(c for c in r if c.startswith("$")).lstrip("$").replace(",", "")) for r in rows]
        assert len(rows) >= 2 and hourly == sorted(hourly)

    def test_every_row_has_its_monthly_price(self, new_model):
        for r in _options(new_model([], dense())):
            hr, mo = [float(c.lstrip("$").replace(",", "")) for c in r if c.startswith("$")]
            # monthly comes from the unrounded hourly price: up to half a cent x 730 h apart
            assert mo == pytest.approx(hr * 730, abs=0.005 * 730 + 1)

    def test_the_pick_is_highlighted_in_colour(self, new_model, monkeypatch):
        from recommend_instance import render_summary
        from recommend_instance.ux import _AnsiPalette
        monkeypatch.setattr(render_summary, "_palette", lambda _on: _AnsiPalette)
        out = new_model([], dense())
        row = next(ln for ln in out.splitlines() if "[recommended]" in ln)
        assert row.split("  ", 1)[1].lstrip().startswith(_AnsiPalette.GREEN + _AnsiPalette.BOLD + "→")
        assert f"{_AnsiPalette.GREEN}[recommended]" in row


class TestNumbers:
    def test_the_headline(self, new_model):
        head = new_model([], ergo()).splitlines()[1]
        spec = ergo()
        assert f"{spec.params / 1e12:.3g}T params" in head and "MoE" in head
        assert f"{spec.active_params / 1e9:.3g}B active" in head
        assert "mxfp4" in head and "1M-token window" in head

    def test_monthly_is_730_hours(self, new_model):
        pick = _pick(new_model([], ergo()))
        hourly = float(re.search(r"\$([\d,.]+)/hr", pick).group(1).replace(",", ""))
        monthly = float(re.search(r"~\$([\d,]+)/mo", pick).group(1).replace(",", ""))
        assert hourly == pytest.approx(STATIC_PRICES["p5e.48xlarge"], abs=0.005)
        assert monthly == pytest.approx(hourly * 730, abs=1)
        assert "on demand in us-west-2" in pick

    def test_the_context_is_what_the_layout_holds(self, new_model):
        out = new_model(["--json"], ergo())
        import json
        d = json.loads(out)
        assert d["recommended"]["layout"] == "TP8"
        text = _row(new_model([], ergo()), "Context")
        # TP8 on H200 holds the whole 1M window ("the model's full window, N tokens").
        held = int(re.search(r"~?([\d,]+) tokens", text).group(1).replace(",", ""))
        # the same function the verbose box uses, on the deployed option
        from recommend_instance.recommend import apply_deployed_layouts, find_options
        from recommend_instance.recipes import recipe_for
        from recommend_instance.vram import estimate_vram
        spec = ergo()
        vram = estimate_vram(spec, "mxfp4", "fp16", 8192, 1, 1)
        opts = find_options(total_need_gb=vram.total_gb, num_heads=64, tp_pin=None, require_in_cluster=False,
                            safety_margin=0.1, prices=STATIC_PRICES, max_price=1e9, model=spec, weight_q="mxfp4")
        o = next(o for o in apply_deployed_layouts(opts, recipe_for(spec.architecture, spec.model_id), spec, "mxfp4", "fp16", 1,
                                                   vram=vram) if o.instance.name == "p5e.48xlarge")
        args = argparse.Namespace(max_model_len=-1, kv_quant="fp16", seq=8192)
        expected = context_tokens(spec, vram, o, args)
        assert held == (spec.max_position if "full window" in text else round(expected, -2))
        assert expected >= held, "the KV cache holds what the row says"

    def test_users_at_once_for_a_small_model(self, new_model):
        speed = _row(new_model([], dense()), "Speed")
        assert speed.startswith("~") and "for one user" in speed


class TestServingAndWeights:
    def test_ergo(self, new_model):
        out = new_model([], ergo())
        assert _row(out, "Serving") == "vLLM · Ergo's recipe · speculative decoding with Amazon-FMR/Ergo-dspark"
        assert "gpu-large pool" in _row(out, "Weights")

    def test_a_fleet_says_what_the_manifest_runs(self, new_model):
        out = new_model(["--users", "400", "--target-tok-s", "20", "--show-manifest"], dense())
        spec = _manifest(out)["spec"]
        assert re.match(rf"✓ {spec['replicas']}× ", _pick(out))
        assert f"vLLM, {spec['replicas']} replicas" in _row(out, "Serving")
        assert f"over {spec['replicas']} replicas" in _row(out, "Speed")
        assert f"for {spec['replicas']} replicas" in _row(out, "Cost")

    def test_scale_to_zero(self, new_model):
        out = new_model(["--min-replicas", "0"], dense())
        assert "llm-d, scales to zero" in _row(out, "Serving")

    def test_several_nodes(self, new_model):
        out = new_model(["--nodes", "2", "--instance-type", "g6.8xlarge", "--show-manifest"],
                        dense(params=14.8e9, mid="Qwen/Qwen3-14B"))
        assert re.match(r"✓ 2× g6\.8xlarge · 1× L4 24 GB per node · PP2 · ", _pick(out))
        assert _row(out, "Serving").startswith("vLLM multi-node over 2 nodes")
        assert _manifest(out)["kind"] == "MultiNodeEndpoint"


class TestWarnings:
    def test_a_gated_model_needs_the_token_secret(self, new_model):
        out = " ".join(w for w in new_model([], dense(gated=True)).split() if w != "│")
        assert "⚠" in out and "hf-token Secret" in out

    def test_a_capacity_block(self, new_model):
        out = " ".join(w for w in new_model(["--instance-type", "p6-b300.48xlarge"], ergo()).split() if w != "│")
        assert "often available only through a Capacity Block. If the node does not launch: ./platformctl capacity p6-b300.48xlarge" in out

    def test_a_large_model_not_cached(self, new_model):
        out = " ".join(w for w in new_model([], ergo()).split() if w != "│")
        assert "./platformctl cache-model Amazon-FMR/Ergo" in out

    def test_nothing_to_warn_about(self, new_model):
        out = new_model([], dense())
        assert "⚠" not in out

    def test_over_max_price_rows_are_flagged(self, new_model):
        out = new_model(["--max-price", "70"], ergo())
        row = next(ln for ln in _section(out, "Options") if ln.lstrip().startswith("p6-b300.48xlarge"))
        assert "[over --max-price]" in row


class TestNoFit:
    def test_what_is_short_and_how_to_fit(self, new_model):
        huge = dense(params=40e12, mid="org/huge")
        out = new_model([], huge)
        assert "✗ Fits no node" in out and "GiB of GPU memory" in out and "deploy  " not in out


class TestBedrock:
    def test_the_same_shape(self, monkeypatch, capsys):
        monkeypatch.setenv("NO_COLOR", "1")
        fm = {"modelId": "amazon.nova-lite-v1:0", "modelName": "Nova Lite", "providerName": "Amazon"}
        monkeypatch.setattr(bedrock, "detect_region", lambda e: "us-west-2")
        monkeypatch.setattr(bedrock, "list_text_models", lambda r: [fm])
        monkeypatch.setattr(bedrock, "system_profiles_by_model", lambda r: {})
        monkeypatch.setattr(bedrock, "token_prices", lambda r, f: (6e-8, 2.4e-7))
        assert cli.main(["--source", "bedrock", "nova-lite", "--show-manifest"]) == 0
        out = capsys.readouterr().out
        assert out.splitlines()[1].startswith("amazon.nova-lite-v1:0 · Amazon")
        assert _pick(out).startswith("✓ nova-lite · amazon.nova-lite-v1:0")
        assert "$0.06 per 1M input tokens · $0.24 per 1M output tokens" in _row(out, "Price")
        assert "┌─ Options" not in out and out.splitlines()[-2].startswith("deploy  ./platformctl new-model --source bedrock")
        assert 'inputCostPerToken: "0.00000006"' in out
