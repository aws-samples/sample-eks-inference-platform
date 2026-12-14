"""The largest GPU nodes get a pool of their own, with local NVMe as scratch.

p5, p5e, p5en, p6-b200 and p6-b300 carry 8 local NVMe drives (EC2: 30.4 TB on
p6). In `gpu-inference` they shared one EBS volume size with every small GPU
node, so a 600+ GB model needed that volume raised for all of them, and the
weights were written at gp3's 500 MB/s. The `gpu-large` pool launches only
these families, with `instanceStorePolicy: RAID0` (Karpenter puts kubelet and
containerd storage on the NVMe array; Bottlerocket 1.22 and later), and
`gpu-inference` stops launching them. Its nodes carry the same
`workload-type: gpu-inference` label, so no model's manifest changes.

Terraform addresses the pool objects by their position in the rendered file
list (karpenter.tf): the new file must come after every existing one, or the
objects behind it would be replaced (and their nodes deleted) on upgrade.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import yaml

from recommend_instance import catalog

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "terraform/30.eks/30.cluster"
KARPENTER = STAGE / "karpenter"
LARGE = ["p5", "p5e", "p5en", "p6-b200", "p6-b300"]


def _render(text: str) -> str:
    """The file as Terraform renders it without reservations: a placeholder on
    a line of its own becomes an empty line, any other one a value."""
    text = re.sub(r"(?m)^[ \t]*\$\{[a-z_]+\}[ \t]*$", "", text)
    return re.sub(r"\$\{[a-z_]+\}", "PLACEHOLDER", text)


def _docs(path: Path) -> list[dict]:
    return [d for d in yaml.safe_load_all(_render(path.read_text(encoding="utf-8"))) if d]


def _by_kind(docs: list[dict], kind: str) -> dict:
    (doc,) = [d for d in docs if d["kind"] == kind]
    return doc


class TestThePool:
    @pytest.fixture(scope="class")
    def docs(self):
        return _docs(KARPENTER / "large-gpu.yaml")

    def test_its_node_class_uses_the_local_nvme(self, docs):
        spec = _by_kind(docs, "EC2NodeClass")["spec"]
        assert _by_kind(docs, "EC2NodeClass")["metadata"]["name"] == "gpu-large"
        assert spec["instanceStorePolicy"] == "RAID0"
        assert spec["amiSelectorTerms"] == [{"alias": "bottlerocket@latest"}]

    def test_it_matches_gpu_inference_in_everything_else(self, docs):
        large = _by_kind(docs, "EC2NodeClass")["spec"]
        inference = _by_kind(_docs(KARPENTER / "gpu-inference.yaml"), "EC2NodeClass")["spec"]
        for key in ("role", "subnetSelectorTerms", "securityGroupSelectorTerms", "metadataOptions", "userData"):
            assert large[key] == inference[key], key
        raw = (KARPENTER / "large-gpu.yaml").read_text(encoding="utf-8")
        assert "${gpu_capacity_reservation_selector}" in raw, "Capacity Blocks reach these nodes too"

    def test_it_launches_only_the_large_families(self, docs):
        pool = _by_kind(docs, "NodePool")
        assert pool["metadata"]["name"] == "gpu-large"
        reqs = {r["key"]: r for r in pool["spec"]["template"]["spec"]["requirements"]}
        assert reqs["karpenter.k8s.aws/instance-family"]["operator"] == "In"
        assert "${gpu_large_families}" in (KARPENTER / "large-gpu.yaml").read_text(encoding="utf-8")
        assert reqs["kubernetes.io/arch"]["values"] == ["amd64"]

    def test_model_pods_select_it_as_they_are(self, docs):
        tpl = _by_kind(docs, "NodePool")["spec"]["template"]
        assert tpl["metadata"]["labels"]["workload-type"] == "gpu-inference"
        assert tpl["spec"]["taints"] == [{"key": "nvidia.com/gpu", "effect": "NoSchedule"}]

    def test_it_has_its_own_gpu_limit(self, docs):
        assert int(_by_kind(docs, "NodePool")["spec"]["limits"]["nvidia.com/gpu"]) > 0


class TestTerraform:
    def _tf(self) -> str:
        return (STAGE / "karpenter.tf").read_text(encoding="utf-8")

    def test_the_families_are_defined_once(self):
        m = re.search(r'gpu_large_family_list\s*=\s*\[([^\]]*)\]', self._tf())
        assert m and re.findall(r'"([^"]+)"', m.group(1)) == LARGE
        assert re.search(r"gpu_large_families\s*=\s*jsonencode\(local\.gpu_large_family_list\)", self._tf())

    def test_gpu_inference_no_longer_launches_them(self):
        assert re.search(r"gpu_inference_excluded_families\s*=\s*jsonencode\(concat\(local\.gpu_inference_excluded_families_base, "
                         r"local\.gpu_large_family_list, local\.gpu_refused_for_driver\)\)", self._tf())

    def test_both_renderings_pass_the_list(self):
        assert len(re.findall(r"^\s*gpu_large_families\s*=\s*local\.gpu_large_families\s*$", self._tf(), flags=re.M)) == 2

    def test_every_existing_pool_object_keeps_its_position(self):
        """kubectl_manifest.karpenter_manifests[i] is the i-th document of the
        files in name order. The release's documents must stay first, in order."""
        def names(ref: str | None) -> list[tuple[str, str]]:
            files = sorted(p.name for p in KARPENTER.glob("*.yaml")) if ref is None else sorted(
                subprocess.run(["git", "ls-tree", "--name-only", f"{ref}:terraform/30.eks/30.cluster/karpenter"],
                               capture_output=True, text=True, check=True, cwd=ROOT).stdout.split())
            out = []
            for f in files:
                text = (KARPENTER / f).read_text(encoding="utf-8") if ref is None else subprocess.run(
                    ["git", "show", f"{ref}:terraform/30.eks/30.cluster/karpenter/{f}"],
                    capture_output=True, text=True, check=True, cwd=ROOT).stdout
                docs = [d for d in yaml.safe_load_all(_render(text)) if d]
                out += [(d["kind"], d["metadata"]["name"]) for d in docs]
            return out

        before, now = names("v2026.12.1"), names(None)
        assert now[:len(before)] == before
        assert now[len(before):] == [("EC2NodeClass", "gpu-large"), ("NodePool", "gpu-large")]


class TestRecommender:
    def test_it_knows_the_same_families(self):
        assert catalog.CLUSTER_LARGE_FAMILIES == frozenset(LARGE)

    @pytest.mark.parametrize("name, pool", [
        ("p5en.48xlarge", "gpu-large"), ("p6-b200.48xlarge", "gpu-large"), ("p6-b300.48xlarge", "gpu-large"),
        ("g6e.12xlarge", "gpu-inference"), ("g6e.48xlarge", "gpu-inference"),
    ])
    def test_each_dedicated_type_has_one_pool(self, name, pool):
        inst = next(i for i in catalog.INSTANCES if i.name == name)
        assert catalog.dedicated_nodepool(inst) == pool
        assert catalog.nodepool_refusal(inst, "gpu-inference") is None, "the models' node selector reaches both"

    def test_a_large_model_is_told_where_its_weights_are_staged(self, monkeypatch, capsys):
        from test_model_coverage import ergo, new_model as _unused  # noqa: F401
        from recommend_instance import cli
        monkeypatch.setenv("NO_COLOR", "1")
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: ergo())
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "us-east-1")
        monkeypatch.setattr(cli, "resolve_prices",
                            lambda *_: ({i.name: i.price_usd_h for i in catalog.INSTANCES}, "static"))
        monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)
        assert cli.main(["Amazon-FMR/Ergo", "--instance-type", "p5en.48xlarge"]) == 0
        out = capsys.readouterr().out
        assert "gpu_node_volume_size_gib" not in out
        assert "gpu-large" in out and "local NVMe" in out


def test_gpu_large_is_tried_after_gpu_inference():
    """Karpenter tries NodePools by weight, then by name (later first): at
    equal weight gpu-large came first and took models gpu-inference serves."""
    kdir = Path(__file__).resolve().parents[1] / "terraform/30.eks/30.cluster/karpenter"

    def weight(f, pool):
        doc = (kdir / f).read_text(encoding="utf-8")
        part = doc[doc.index(f"name: {pool}\nspec:"):]
        return int(re.search(r"\n  weight: (\d+)", part).group(1))
    assert weight("large-gpu.yaml", "gpu-large") < weight("gpu-inference.yaml", "gpu-inference")
