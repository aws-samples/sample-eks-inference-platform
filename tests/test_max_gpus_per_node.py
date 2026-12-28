"""--max-price bounds the node a model runs on (spec.maxGpusPerNode).

gpuNames names GPU types, not node sizes: with a type's small nodes sold
out, Karpenter moves on to its larger ones (bench, 2026-12-20: a 1-GPU
model on a 2-GPU g7e.12xlarge). A fixed GPU count (gpusPerNode, tried the
same day) left the model Pending for 22 minutes while no 1-GPU g7e was for
sale. The operator's decision (2026-12-21): the size follows the price.
Without --max-price nothing bounds it (Karpenter launches the cheapest node
available); with it, new-model writes maxGpusPerNode, the largest GPU count
whose cheapest node of every listed type costs at most --max-price, and the
RGDs add karpenter.k8s.aws/instance-gpu-count Lt N+1. No new field for the
operator: the flag already existed.
"""
# ruff: noqa: F811  (new_model is a fixture imported from test_recipe_gpu_types)
from __future__ import annotations

import math

import pytest
import yaml

from recommend_instance import catalog, gpu_list
from test_deployed_layout import qwen7b
from test_manifest_gpu_list import EVERYWHERE
from test_recipe_gpu_types import ROOT, STATIC_PRICES, _manifest, ergo, new_model  # noqa: F401

RTX = ("rtx-pro-server-6000",)    # g7e: 1 GPU $3.36-5.27, 2 $8.29, 4 $16.57, 8 $33.14 (catalog)


@pytest.fixture(autouse=True)
def _every_region_offers(monkeypatch):
    monkeypatch.setattr(catalog, "_REGION_OFFERINGS", None)


class TestTheLargestNode:
    def test_no_cap_no_bound(self):
        assert gpu_list.largest_node(RTX, 1, math.inf, {}) == 0

    def test_a_cap_under_the_two_gpu_node(self):
        assert gpu_list.largest_node(RTX, 1, 6.0, {}) == 1

    def test_a_cap_over_the_two_gpu_node(self):
        assert gpu_list.largest_node(RTX, 1, 9.0, {}) == 2

    def test_a_cap_over_every_node_needs_no_bound(self):
        assert gpu_list.largest_node(RTX, 1, 40.0, {}) == 0

    def test_the_model_s_own_gpus_are_the_floor(self):
        """A 2-GPU model: the 1-GPU nodes do not count."""
        assert gpu_list.largest_node(RTX, 2, 9.0, {}) == 2

    def test_the_tightest_listed_type_decides(self):
        """$12: g7e up to 2 GPUs ($8.29), g6e's 4-GPU node is $10.49: 2."""
        assert gpu_list.largest_node(RTX + ("l40s",), 1, 12.0, {}) == 2

    def test_regional_prices_count(self):
        assert gpu_list.largest_node(RTX, 1, 9.0, {"g7e.12xlarge": 9.5}) == 1

    def test_a_node_the_region_does_not_sell_does_not_count(self):
        """No price (None): not offered there. Without the 2-GPU node, $9
        allows 1; without the 8-GPU node, $20 allows every size sold."""
        assert gpu_list.largest_node(RTX, 1, 9.0, {"g7e.12xlarge": None}) == 1
        assert gpu_list.largest_node(RTX, 1, 20.0, {"g7e.48xlarge": None}) == 0


class TestTheManifest:
    def test_without_max_price_no_field(self, new_model):
        _, out, _ = new_model([], qwen7b(), EVERYWHERE)
        assert "maxGpusPerNode" not in _manifest(out)["spec"]

    def test_with_max_price(self, new_model):
        _, out, _ = new_model(["--max-price", "6"], qwen7b(), EVERYWHERE)
        spec = _manifest(out)["spec"]
        assert spec["maxGpusPerNode"] == gpu_list.largest_node(tuple(spec["gpuNames"]), spec.get("gpuCount", 1),
                                                               6.0, STATIC_PRICES)
        assert spec["maxGpusPerNode"] >= spec.get("gpuCount", 1)

    def test_the_note_says_so(self, new_model):
        _, out, _ = new_model(["--max-price", "6"], qwen7b(), EVERYWHERE)
        most = _manifest(out)["spec"]["maxGpusPerNode"]
        text = " ".join(w for w in out.split() if w != "│")
        assert f"--max-price: no node with more than {most} GPU" in text

    def test_a_whole_node_model_needs_no_bound(self, new_model):
        """Ergo fills an 8-GPU node: no larger node of its types exists."""
        _, out, _ = new_model(["--max-price", "200"], ergo(), EVERYWHERE)
        assert "maxGpusPerNode" not in _manifest(out)["spec"]

    def test_not_with_a_pin(self, new_model):
        _, out, _ = new_model(["--instance-type", "p5e.48xlarge", "--max-price", "200"], ergo(), EVERYWHERE)
        assert "maxGpusPerNode" not in _manifest(out)["spec"]


class TestTheSchema:
    @pytest.mark.parametrize("name", ["vllm-endpoint", "llmd-endpoint", "multinode-endpoint"])
    def test_optional_and_off_by_default(self, name):
        rgd = yaml.safe_load((ROOT / f"platform/config/kro/{name}.yaml").read_text(encoding="utf-8"))
        assert rgd["spec"]["schema"]["spec"]["maxGpusPerNode"] == "integer | default=0"
        assert "gpusPerNode" not in rgd["spec"]["schema"]["spec"]
