"""gpuNames lists every GPU type the manifest runs on as written; Karpenter
launches the cheapest available.

Bench, 2026-12-19: NemoChonk-Nano pinned to p5.4xlarge stayed Pending for 30
minutes (no H100 capacity in the cluster's zones) while other GPUs that hold
it were for sale. The operator's decision (2026-12-20): no pin; the manifest
names the GPU types that run it exactly as written (same GPU count, layout,
flags, environment, CPU and memory) and Karpenter picks the cheapest one it
can launch. The recommendation is that cheapest one. A GPU type costing more
than MAX_FLOOR_PREMIUM times it is not listed (a 7B model does not fall back
to an H100 node).
"""
# ruff: noqa: F811  (new_model is a fixture imported from test_recipe_gpu_types)
from __future__ import annotations

import pytest

from recommend_instance import catalog, cli, gpu_list
from recommend_instance.recipes import gpu_name
from recommend_instance.scaling import MAX_FLOOR_PREMIUM
from test_deployed_layout import qwen7b
from test_recipe_gpu_types import _manifest, ergo, new_model  # noqa: F401

EVERYWHERE = frozenset(i.name for i in catalog.INSTANCES)
INSTANCE = {i.name: i for i in catalog.INSTANCES}


def _cheapest(gpu: str, gpus: int) -> float:
    return min(i.price_usd_h for i in catalog.INSTANCES if gpu_name(i.gpu) == gpu and i.num_gpus == gpus)


_SEEN = {}


def cli_args():
    """The parsed arguments of the last new-model run (args.choice)."""
    return _SEEN["args"]


@pytest.fixture(autouse=True)
def _keep_args(monkeypatch):
    real = cli._list_manifest_gpus

    def keep(model, vram, pick, cands, args, scaling, prices):
        _SEEN["args"] = args
        return real(model, vram, pick, cands, args, scaling, prices)
    monkeypatch.setattr(cli, "_list_manifest_gpus", keep)


class TestTheList:
    def test_a_model_without_a_recipe_lists_the_gpus_that_run_it(self, new_model):
        code, out, err = new_model([], qwen7b(), EVERYWHERE)
        assert code in (0, None), err
        spec = _manifest(out)["spec"]
        assert len(spec["gpuNames"]) > 1 and "instanceType" not in spec

    def test_the_recommendation_is_the_cheapest_listed(self, new_model):
        _, out, _ = new_model([], qwen7b(), EVERYWHERE)
        pick = next(ln for ln in out.splitlines() if ln.startswith("│  ✓ ")).split()[2]
        names = _manifest(out)["spec"]["gpuNames"]
        cands, chosen, _ = cli_args().choice
        assert chosen.instance.name == pick and gpu_name(INSTANCE[pick].gpu) == names[0]
        listed = [c for c in cands if c.group is None and c.fleet is None and gpu_name(c.instance.gpu) in names
                  and c.option.total_gpus == chosen.option.total_gpus and c.usable and not any(c.blocked)]
        assert chosen.price_usd_h == min(c.price_usd_h for c in listed)

    def test_nothing_listed_costs_more_than_the_premium(self, new_model):
        _, out, _ = new_model([], qwen7b(), EVERYWHERE)
        spec = _manifest(out)["spec"]
        prices = [_cheapest(g, spec.get("gpuCount", 1)) for g in spec["gpuNames"]]
        assert max(prices) <= min(prices) * MAX_FLOOR_PREMIUM

    def test_gpus_whose_recipe_flags_differ_are_not_listed(self, new_model):
        """Ergo's B300 page carries other flags than its H200 layout; B200
        renders the same manifest (1.8x the price: a fallback)."""
        _, out, _ = new_model([], ergo(), EVERYWHERE)
        names = _manifest(out)["spec"]["gpuNames"]
        assert set(names) == {"h200", "b200"} and "b300" not in names

    def test_a_pin_is_unchanged(self, new_model):
        _, out, _ = new_model(["--instance-type", "p5e.48xlarge"], ergo(), EVERYWHERE)
        spec = _manifest(out)["spec"]
        assert spec["instanceType"] == "p5e.48xlarge" and "gpuNames" not in spec

    def test_the_note_names_the_list_and_suggests_no_pin(self, new_model):
        _, out, _ = new_model([], qwen7b(), EVERYWHERE)
        text = " ".join(w for w in out.split() if w != "│")
        assert "Karpenter launches the cheapest available" in text
        assert "add --instance-type" not in text


class TestComparable:
    def test_gpu_lines_and_comments_do_not_count(self):
        a = 'spec:\n  gpuNames: [h100]   # x\n  minVramPerGpuGiB: 79\n  workerMemory: "63Gi"   # one\n'
        b = 'spec:\n  gpuNames: [l40s]\n  minVramPerGpuGiB: 45\n  workerMemory: "63Gi"   # two\n'
        assert gpu_list.comparable(a) == gpu_list.comparable(b)

    def test_a_flag_counts(self):
        a = '  extraArgs:\n    - "--max-num-seqs"\n    - "32"\n'
        assert gpu_list.comparable(a) != gpu_list.comparable('  extraArgs:\n')
