"""One process picks what new-model recommends, for every model and region.

Until 2026-12-09 the pick came from three paths with rules of their own: a
filter that kept a recipe with its own image on the GPUs it names (so in
eu-north-1 Ergo's B200 and 2x H100 alternatives were never shown), a
multi-node fallback used only when no single node held the model, which
printed only its cheapest group and ignored that filter (in eu-central-1:
Ergo's image on five L40S nodes, 2x p5.48xlarge never shown), and the fleet
sizing. Now (choice.py):

- candidates: one node of each type and groups of nodes, both always;
- the pick: a recipe with its own image puts the GPUs closest to its own
  first; one node before a group; the cheapest at a usable speed;
- the options table: the pick, the cheapest and fastest, each closeness's
  pick, the cheapest group, and the price/speed frontier, at most five rows.

The output never calls a choice tested or untested: it is an estimate.
"""
# ruff: noqa: F811  (new_model is a fixture imported from test_recipe_gpu_types)
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from recommend_instance import catalog, choice, recipes
from recommend_instance.recipes import recipe_for
from test_recipe_gpu_types import STOCKHOLM, _manifest, ergo, llama, new_model  # noqa: F401  (fixture)
from test_recommend_region import FRANKFURT

EVERYWHERE = frozenset(i.name for i in catalog.INSTANCES)
INSTANCE = {i.name: i for i in catalog.INSTANCES}
GPU = {i.gpu: i for i in catalog.INSTANCES}


def _text(out: str) -> str:
    return " ".join(w for w in out.split() if w != "│")


def _rows(out: str) -> list[str]:
    """The options table's rows, stripped of the rail."""
    lines = out.splitlines()
    start = next(i for i, ln in enumerate(lines) if "┌─ Options" in ln)
    rows = []
    for ln in lines[start + 2:]:
        if ln.startswith("└"):
            break
        rows.append(ln.lstrip("│ "))
    return rows


class TestCloseness:
    def recipe(self):
        return recipe_for(ergo().architecture, ergo().model_id)

    @pytest.mark.parametrize("gpu, level", [
        ("H200 141GB", choice.RECIPE_GPU), ("B300 288GB", choice.RECIPE_GPU),          # the site verified them
        ("H100 80GB", choice.RECIPE_ARCHITECTURE), ("B200 180GB", choice.RECIPE_ARCHITECTURE),   # same capability
        ("RTX PRO 6000", choice.OTHER_GPU), ("L40S", choice.OTHER_GPU),               # Blackwell, but 12.0
    ])
    def test_ergos_gpus(self, gpu, level):
        assert choice.closeness(self.recipe(), gpu) == level

    def test_without_a_recipe_there_is_none(self):
        assert choice.closeness(None, "L4") is None

    def test_only_a_recipe_with_its_own_image_pins_the_hardware(self):
        assert choice.pins_hardware(self.recipe())
        assert not choice.pins_hardware(recipes.Recipe(architecture="x", source="", checked=""))


def cand(name: str, price: float, speed: float, *, nodes: int = 1, level=None, usable: bool = True,
         follows: bool = True, blocked=(False, False, False, False)) -> choice.Candidate:
    inst = INSTANCE[name]
    if nodes > 1:
        group = SimpleNamespace(instance=inst, nodes=nodes, price_usd_h=price, total_gpus=inst.num_gpus * nodes)
        return choice.Candidate(group=group, closeness=level, one_user=speed, at_load=speed, usable=usable,
                                follows_recipe=follows, blocked=blocked, layout=f"PP{nodes}")
    option = SimpleNamespace(instance=inst, price_usd_h=price, total_gpus=inst.num_gpus)
    return choice.Candidate(option=option, closeness=level, one_user=speed, at_load=speed, usable=usable,
                            blocked=blocked, layout="1 GPU")


class TestChoose:
    def test_the_recipes_gpu_first_when_it_pins_the_hardware(self):
        near = cand("p6-b200.48xlarge", 100, 200, level=choice.RECIPE_ARCHITECTURE)
        own = cand("p6-b300.48xlarge", 140, 200, level=choice.RECIPE_GPU)
        other = cand("g7e.48xlarge", 33, 150, level=choice.OTHER_GPU)
        assert choice.choose([near, own, other], pins=True) is own
        assert choice.choose([near, other], pins=True) is near           # its kernels, before another GPU
        assert choice.choose([near, own, other], pins=False) is other   # else the cheapest

    def test_one_h100_before_eight_h200_for_a_model_one_gpu_holds(self):
        """ZAYA1.5-8B and NemoChonk-Nano (2026-12-19): recipes verified on H200, which
        EC2 sells only as 8 GPUs ($63/hr); one H100 holds either ($6.88/hr)."""
        h200 = cand("p5en.48xlarge", 63.3, 408, level=choice.RECIPE_GPU)
        h100 = cand("p5.4xlarge", 6.88, 349, level=choice.RECIPE_ARCHITECTURE)
        assert choice.choose([h200, h100], pins=True) is h100
        slow = cand("p5.4xlarge", 6.88, 3, level=choice.RECIPE_ARCHITECTURE, usable=False)
        assert choice.choose([h200, slow], pins=True) is h200          # unless that one is too slow

    def test_one_node_before_a_cheaper_group(self):
        node = cand("p5e.48xlarge", 63, 89, level=choice.RECIPE_GPU)
        group = cand("g7e.12xlarge", 41, 24, nodes=5, level=choice.RECIPE_GPU)
        assert choice.choose([node, group], pins=True) is node

    def test_a_usable_group_before_a_node_too_slow(self):
        slow = cand("g6.12xlarge", 5, 4, usable=False)
        group = cand("p5.48xlarge", 110, 37, nodes=2)
        assert choice.choose([slow, group], pins=False) is group

    def test_the_group_on_the_recipes_layout_first(self):
        own = cand("p5.48xlarge", 110, 37, nodes=2)
        other = cand("g7e.12xlarge", 41, 24, nodes=5, follows=False)
        assert choice.choose([other, own], pins=False) is own

    def test_what_cannot_launch_comes_last(self):
        refused = cand("g6.2xlarge", 1, 50, blocked=(True, False, False, False))
        ok = cand("g6e.2xlarge", 2, 70)
        assert choice.choose([refused, ok], pins=False) is ok

    def test_the_cheapest_usable_unless_it_costs_far_more(self):
        slow = cand("g6.2xlarge", 1, 5, usable=False)
        fast = cand("g6e.2xlarge", 2, 70)
        far = cand("p5.4xlarge", 7, 190)
        assert choice.choose([slow, fast], pins=False) is fast
        assert choice.choose([slow, far], pins=False) is slow            # 7x the cheapest: MAX_FLOOR_PREMIUM


class TestAlternatives:
    def test_the_frontier_without_what_is_beaten(self):
        pick = cand("g7e.4xlarge", 4, 145)
        beaten = cand("g6.12xlarge", 4.6, 66)                  # dearer and slower than the pick
        faster = cand("p5.4xlarge", 6.9, 190)
        fastest = cand("p5.48xlarge", 55, 345)
        rows = choice.alternatives([pick, beaten, faster, fastest], pick, pins=False)
        assert rows == [pick, faster, fastest]

    def test_each_closeness_and_the_fastest_recipe_gpu_when_pinned(self):
        pick = cand("p5e.48xlarge", 63, 89, level=choice.RECIPE_GPU)
        b300 = cand("p6-b300.48xlarge", 142, 235, level=choice.RECIPE_GPU)
        b200 = cand("p6-b200.48xlarge", 114, 235, level=choice.RECIPE_ARCHITECTURE)
        cheap = cand("g7e.12xlarge", 41, 24, nodes=5, level=choice.OTHER_GPU)
        rows = choice.alternatives([pick, b300, b200, cheap], pick, pins=True)
        assert rows == [cheap, pick, b200, b300]               # B300 stays though B200 matches it for less

    def test_at_most_five_by_price(self):
        cands = [cand("g6.2xlarge", 1 + n, 10 + 10 * n) for n in range(9)]
        rows = choice.alternatives(cands, cands[0], pins=False)
        assert len(rows) <= choice.ALTERNATIVES and [r.price_usd_h for r in rows] == sorted(r.price_usd_h for r in rows)


class TestErgoByRegion:
    def test_with_every_type_the_recipes_gpu_and_its_alternatives(self, new_model):
        code, out, err = new_model([], ergo(), EVERYWHERE)
        assert code == 0, out + err
        assert re.search(r"^│  ✓ p5e\.48xlarge", out, flags=re.M)
        rows = _rows(out)
        assert any(r.startswith("p6-b300.48xlarge") and "[recipe's GPU]" in r for r in rows)
        assert any(r.startswith("p6-b200.48xlarge") and "[recipe's GPU architecture]" in r for r in rows)

    def test_without_b300_h200_and_the_b200_next_to_it(self, new_model):
        _, out, _ = new_model([], ergo(), STOCKHOLM)
        assert re.search(r"^│  ✓ p5e\.48xlarge", out, flags=re.M)
        assert any(r.startswith("p6-b200.48xlarge") for r in _rows(out))

    def test_without_h200_or_b300_two_h100_nodes_and_why(self, new_model):
        code, out, err = new_model([], ergo(), FRANKFURT - {"p6-b200.48xlarge"})
        assert code == 0, out + err
        m = _manifest(out)
        assert (m["kind"], m["spec"]["instanceType"], m["spec"]["nodes"]) == ("MultiNodeEndpoint", "p5.48xlarge", 2)
        text = _text(out)
        assert "Ergo's recipe was published for B300 and H200; eu-north-1 offers neither" in text
        assert "H100 has the same GPU architecture as the recipe's H200" in text
        assert "both p5.48xlarge nodes must launch at once" in text
        rows = _rows(out)
        assert len(rows) >= 2 and any("[not the recipe's GPU]" in r and "nodes]" in r for r in rows)

    def test_no_other_region_is_named(self, new_model):
        _, out, _ = new_model([], ergo(), FRANKFURT - {"p6-b200.48xlarge"})
        text = _text(out)
        assert "offers neither (availability varies by region: try another)" in text
        assert not re.search(r"\b(us|eu|ap|ca|sa|me|af|il|mx)-[a-z]+-\d\b", text.replace("eu-north-1", ""))


class TestEveryModel:
    def test_without_a_pinning_recipe_the_cheapest_usable_one(self, new_model):
        # No recipe here (test_recipe_renderings covers one on the platform's image).
        _, out, _ = new_model([], llama(), EVERYWHERE)
        rows = [r for r in _rows(out) if "[under" not in r]
        price = [float(re.search(r"\$([\d,.]+)", r).group(1).replace(",", "")) for r in rows]
        assert rows[price.index(min(price))].startswith("→")
        assert "recipe's GPU" not in out

    def test_a_type_no_node_of_which_holds_it_runs_as_a_group_of_it(self, new_model):
        code, out, err = new_model(["--instance-type", "p5.48xlarge"], ergo(), EVERYWHERE)
        assert code == 0, out + err
        m = _manifest(out)
        assert (m["kind"], m["spec"]["instanceType"]) == ("MultiNodeEndpoint", "p5.48xlarge")

    def test_json_lists_the_rows_and_the_pick(self, new_model):
        _, out, _ = new_model(["--json"], ergo(), EVERYWHERE)
        doc = json.loads(out[out.index("{"):])["choice"]
        assert doc["recipe_pins_hardware"] is True
        assert [o["instance"] for o in doc["options"] if o["recommended"]] == ["p5e.48xlarge"]
        assert {o["recipe_gpu"] for o in doc["options"]} >= {"recipe_gpu", "recipe_gpu_architecture"}

    @pytest.mark.parametrize("argv, offered", [
        ([], EVERYWHERE), ([], FRANKFURT), ([], STOCKHOLM), (["--verbose"], FRANKFURT),
        (["--users", "64", "--target-tok-s", "50"], EVERYWHERE), (["--verbose"], EVERYWHERE)])
    def test_never_tested_or_untested(self, new_model, argv, offered):
        _, out, err = new_model(argv, ergo(), offered)
        assert not re.search(r"\b(un)?tested\b", out + err, flags=re.I)


class TestTheDeployDoesNotPinTheType:
    """Karpenter launches what the manifest allows: the output says that the
    recommended type is not guaranteed, and how to pin it (the owner asked)."""

    def test_said_with_the_gpu_types_and_no_pin_suggested(self, new_model):
        """The operator's decision (2026-12-20): no pin; Karpenter picks from
        the manifest's GPU types (test_manifest_gpu_list.py)."""
        _, out, _ = new_model([], ergo(), EVERYWHERE)
        text = _text(out)
        assert "The deploy does not pin p5e.48xlarge: Karpenter launches the cheapest available node" in text
        assert "add --instance-type" not in text

    def test_pinned_with_instance_type(self, new_model):
        _, out, _ = new_model(["--instance-type", "p5e.48xlarge"], ergo(), EVERYWHERE)
        assert "does not pin" not in out
        assert "The deploy pins p5e.48xlarge (--instance-type)" in _text(out)

    def test_a_group_is_always_pinned_and_says_so(self, new_model):
        _, out, _ = new_model([], ergo(), FRANKFURT - {"p6-b200.48xlarge"})
        assert _manifest(out)["kind"] == "MultiNodeEndpoint" and "does not pin" not in out
        assert "The deploy pins p5.48xlarge: the manifest names it (instanceType), and all 2 nodes" in _text(out)

    @pytest.mark.parametrize("argv", [[], ["--verbose"], ["--deploy"]])
    def test_said_in_every_output(self, new_model, argv, monkeypatch):
        from recommend_instance import gitops
        monkeypatch.setattr(gitops, "deploy_model", lambda *a, **k: 0)
        for offered in (EVERYWHERE, FRANKFURT - {"p6-b200.48xlarge"}):
            _, out, _ = new_model(argv, ergo(), offered)
            assert "The deploy " in out and " pin" in out

    def test_the_llmd_tiers_cannot_pin(self, new_model):
        _, out, _ = new_model(["--tier", "llm-d", "--min-replicas", "0"], llama(), EVERYWHERE)
        assert "Karpenter launches the cheapest available node with one of the GPU types" in _text(out)
