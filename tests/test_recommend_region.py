"""new-model recommends only instance types the region offers.

The catalog is global; regions are not. In eu-central-1 the recommender chose
p6-b200.48xlarge for Amazon-FMR/Ergo, a type that region does not offer, with
only a warning about the missing regional price. EC2's own list
(DescribeInstanceTypeOfferings) now decides: a type the region does not offer
is never recommended, in no path (one node, the alternatives, a group of
nodes), and pinning one is refused. When the list cannot be read (no
credentials), nothing is left out, as before.
"""
from __future__ import annotations

import json
import time

import pytest

from recommend_instance import catalog, cli, pricing
from recommend_instance.model import ModelSpec
from new_model_output import manifest as _show_manifest, manifest_text as _show_manifest_text  # noqa: E402,F401

STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}
# EC2, 2026-12-03: what eu-central-1 offers of the large GPU types.
FRANKFURT = frozenset(i.name for i in catalog.INSTANCES
                      if i.name not in {"p5en.48xlarge", "p5e.48xlarge", "p6-b200.48xlarge", "p6-b300.48xlarge"})


def ergo() -> ModelSpec:
    return ModelSpec(model_id="Amazon-FMR/Ergo", params=1_105_550_933_760, num_layers=64, hidden_size=8192,
                     num_heads=64, num_kv_heads=8, head_dim=128, vocab_size=262144, max_position=1048576,
                     architecture="ErgoForCausalLM", is_moe=True, num_experts=256, active_experts=8,
                     checkpoint_quant="mxfp4", checkpoint_quant_method="mxfp4", checkpoint_bytes=625_993_710_592)


def llama() -> ModelSpec:
    return ModelSpec(model_id="org/llama", params=int(8e9), num_layers=32, hidden_size=4096, num_heads=32,
                     num_kv_heads=8, head_dim=128, vocab_size=128256, max_position=131072,
                     architecture="LlamaForCausalLM")


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv, spec, offered):
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: spec)
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "eu-central-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "static catalog"))
        monkeypatch.setattr(cli, "resolve_offerings", lambda *_: offered)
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


class TestRecommendations:
    def test_a_type_the_region_does_not_offer_is_never_recommended(self, new_model):
        code, out, err = new_model([], ergo(), FRANKFURT)
        assert code == 0, out + err
        for absent in ("p6-b200.48xlarge", "p6-b300.48xlarge", "p5en.48xlarge", "p5e.48xlarge"):
            assert absent not in out, absent

    def test_then_a_group_of_offered_nodes_is_recommended(self, new_model):
        _, out, _ = new_model([], ergo(), FRANKFURT)
        m = _manifest(out)
        assert m["kind"] == "MultiNodeEndpoint" and m["spec"]["instanceType"] in FRANKFURT

    def test_a_group_for_a_model_whose_recipe_documents_no_group_it_runs_is_flagged(self, new_model):
        # Ergo's recipe documents multi_node_dep only (data parallel across
        # nodes), which MultiNodeEndpoint does not run.
        _, out, _ = new_model([], ergo(), FRANKFURT)
        text = " ".join(w for w in out.split() if w != "│")
        assert "documents only multi_node_dep" in text and "tested" not in text

    def test_without_the_list_nothing_is_left_out(self, new_model):
        _, out, _ = new_model([], ergo(), None)
        assert _manifest(out)["kind"] == "VLLMEndpoint"

    def test_a_small_model_is_unaffected(self, new_model):
        with_list = new_model([], llama(), FRANKFURT)[1]
        without = new_model([], llama(), None)[1]
        assert _manifest(with_list) == _manifest(without)

    def test_pinning_a_type_the_region_does_not_offer_is_refused(self, new_model):
        code, _, err = new_model(["--instance-type", "p6-b200.48xlarge"], ergo(), FRANKFURT)
        assert code == 1 and "not offered in eu-central-1" in err

    def test_a_type_outside_the_catalog_is_not_called_missing_from_the_region(self, new_model):
        code, _, err = new_model(["--instance-type", "x9.8xlarge"], llama(), FRANKFURT)
        assert code == 1 and "not offered" not in err and "catalog" in err

    def test_a_forced_group_of_a_type_the_region_does_not_offer_is_refused(self, new_model):
        code, _, err = new_model(["--nodes", "2", "--instance-type", "p6-b300.48xlarge"], ergo(), FRANKFURT)
        assert code == 1 and "not offered in eu-central-1" in err

    def test_the_largest_node_in_a_no_fit_report_is_one_the_region_offers(self, new_model):
        huge = ergo()
        huge.checkpoint_bytes = 40_000 * 10 ** 9
        _, out, _ = new_model([], huge, FRANKFURT)
        line = next(ln for ln in out.splitlines() if "the largest node" in ln)
        assert "p6-b300" not in line


class _EC2:
    def __init__(self, names=(), error=None):
        self.names, self.error, self.calls = list(names), error, []

    def describe_instance_type_offerings(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        wanted = next(f["Values"] for f in kw["Filters"] if f["Name"] == "instance-type")
        return {"InstanceTypeOfferings": [{"InstanceType": n, "Location": kw.get("Location", "r")}
                                          for n in self.names if n in wanted]}


class TestOfferings:
    def test_the_region_list_comes_from_ec2(self, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        ec2 = _EC2(names=["g6.xlarge", "p5.48xlarge"])
        assert pricing.resolve_offerings("eu-central-1", refresh=True, verbose=False, client=ec2) == \
            frozenset({"g6.xlarge", "p5.48xlarge"})
        kw = ec2.calls[0]
        assert kw["LocationType"] == "region"
        asked = {n for c in ec2.calls for f in c["Filters"] if f["Name"] == "instance-type" for n in f["Values"]}
        assert asked == {i.name for i in catalog.INSTANCES}

    def test_a_failure_means_unknown_not_none_offered(self, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        assert pricing.resolve_offerings("eu-central-1", refresh=True, verbose=False,
                                         client=_EC2(error=RuntimeError("no credentials"))) is None

    def test_the_list_is_cached_per_region(self, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        pricing.resolve_offerings("eu-north-1", refresh=True, verbose=False, client=_EC2(names=["p5en.48xlarge"]))
        assert pricing.resolve_offerings("eu-north-1", refresh=False, verbose=False,
                                         client=_EC2(error=AssertionError("must not be asked"))) == {"p5en.48xlarge"}
        path = tmp_path / "ai-platform" / "offerings-eu-north-1.json"
        doc = json.loads(path.read_text())
        doc["timestamp"] = time.time() - catalog.PRICING_CACHE_TTL_SEC - 1
        path.write_text(json.dumps(doc))
        assert pricing.resolve_offerings("eu-north-1", refresh=False, verbose=False,
                                         client=_EC2(names=["p5.48xlarge"])) == {"p5.48xlarge"}

    def test_the_cli_reads_the_list_through_pricing(self):
        # tests/conftest.py replaces cli.resolve_offerings so no test reaches EC2;
        # this checks that the replaced name is the one main() uses.
        import inspect
        assert "resolve_offerings(args.region" in inspect.getsource(cli.main)
        assert pricing.resolve_offerings is not cli.resolve_offerings, "conftest's stub is in place"
