"""The EFA device plugin runs only on nodes launched with EFA interfaces.

The chart selects nodes by instance type, which says only that a type CAN have
EFA. Karpenter attaches EFA interfaces to a node only when a pod on it requests
vpc.amazonaws.com/efa (a MultiNodeEndpoint with efaPerNode > 0). On every other
EFA-capable node (g6.8xlarge and up, p5, p5e, p5en, p6) the plugin found no
device and crash-looped (E2E upgrade runs, 2026-12-10: "Instance type
g6.8xlarge is not EFA enabled"), which kept its Argo CD app Progressing.

Karpenter has no label for "EFA attached", so the platform makes one: the GPU
pools that run multi-node models allow the label ai-platform/efa (Exists:
Karpenter gives a node launched for a pod that does not ask for it a random
value), a multi-node pod with EFA asks for ai-platform/efa=present, and the
plugin selects that value.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LABEL, VALUE = "ai-platform/efa", "present"
POOLS = [ROOT / "terraform/30.eks/30.cluster/karpenter/gpu-inference.yaml",
         ROOT / "terraform/30.eks/30.cluster/karpenter/large-gpu.yaml"]


def _requirements(path: Path) -> list[dict]:
    # The pool files are Terraform templates; the requirement list is plain YAML.
    text = path.read_text(encoding="utf-8")
    block = text[text.index("      requirements:"):]
    return [ln.strip() for ln in block.splitlines()[1:200]]


def test_the_multi_node_pools_allow_the_efa_label():
    for pool in POOLS:
        lines = _requirements(pool)
        i = lines.index(f"- key: {LABEL}")
        assert lines[i + 1] == "operator: Exists", pool.name


def test_a_multi_node_pod_with_efa_asks_for_an_efa_node():
    text = (ROOT / "platform/config/kro/multinode-endpoint.yaml").read_text(encoding="utf-8")
    selectors = [ln for ln in text.splitlines() if ln.strip().startswith("nodeSelector:")]
    assert len(selectors) == 2, "leader and worker"
    for ln in selectors:
        assert f'"{LABEL}": "{VALUE}"' in ln and "schema.spec.efaPerNode > 0" in ln
        # without EFA the selector is the one it was before
        assert '{"workload-type": "gpu-inference"}' in ln


def test_the_plugin_runs_only_on_efa_nodes():
    values = yaml.safe_load((ROOT / "platform/services/efa-device-plugin/helm-values.yaml").read_text(encoding="utf-8"))
    assert values["nodeSelector"] == {LABEL: VALUE}
