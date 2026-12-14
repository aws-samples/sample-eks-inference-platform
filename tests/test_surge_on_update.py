"""An update of a model that holds a whole GPU node does not launch a second one.

A Deployment's default rolling update starts the new pod before it stops the
old one: for Ergo on a whole 8-GPU node that meant two 8-GPU Spot nodes, twice,
for the length of a load (Stockholm, 2026-12-03). surgeOnUpdate: false first
kept the rolling update with no surge (maxSurge 0, maxUnavailable 100%), and a
second node still started: the new pod is created as soon as the old one
starts terminating, waits for GPUs the old one still holds, and Karpenter
launches a node for it (Ergo on llm-d, twice, 2026-12-06). false now renders
`Recreate`, which creates new pods only once the old ones are gone. true, the
default, renders the Kubernetes defaults, so existing Deployments are unchanged
(and a strategy change never restarts pods). The llm-d tier takes the field
too. Proven on kro (probe RGD, 2026-12-06): both values render, and an existing
Deployment switches both ways.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from test_recipe_gpu_types import STOCKHOLM, _manifest, ergo, llama, new_model  # noqa: F401

import pytest

KRO = Path(__file__).resolve().parents[1] / "platform/config/kro"
STRATEGY = ('${dyn(schema.spec.surgeOnUpdate ? {"type": "RollingUpdate", "rollingUpdate": '
            '{"maxSurge": "25%", "maxUnavailable": "25%"}} : {"type": "Recreate"})}')
# A VLLMEndpoint can share a GPU (shared: true), and a shared model is always
# Recreate (tests/test_shared_gpu_memory.py).
STRATEGY_VLLM = ('${!schema.spec.surgeOnUpdate ? dyn({"type": "Recreate"}) : (schema.spec.shared ? '
                 'dyn({"type": "RollingUpdate", "rollingUpdate": {"maxSurge": 0, "maxUnavailable": 1}}) : '
                 'dyn({"type": "RollingUpdate", "rollingUpdate": {"maxSurge": "25%", "maxUnavailable": "25%"}}))}')


@pytest.mark.parametrize("rgd, strategy", [("vllm-endpoint", STRATEGY_VLLM), ("llmd-endpoint", STRATEGY)])
def test_the_strategy(rgd, strategy):
    doc = yaml.safe_load((KRO / f"{rgd}.yaml").read_text(encoding="utf-8"))
    assert doc["spec"]["schema"]["spec"]["surgeOnUpdate"].startswith("boolean | default=true")
    deploy = next(r for r in doc["spec"]["resources"] if r["id"] == "vllmdeployment")["template"]["spec"]
    assert deploy["strategy"] == strategy


def test_a_whole_node_model_is_updated_without_surge(new_model):  # noqa: F811
    _, out, _ = new_model([], ergo(), STOCKHOLM)
    assert _manifest(out)["spec"]["surgeOnUpdate"] is False


def test_a_small_model_keeps_the_default(new_model):  # noqa: F811
    small = llama()
    small.params = int(8e9)
    _, out, _ = new_model([], small, STOCKHOLM)
    assert "surgeOnUpdate" not in _manifest(out)["spec"]


def test_a_whole_node_model_on_llm_d_too(new_model):  # noqa: F811
    _, out, _ = new_model(["--min-replicas", "0"], ergo(), STOCKHOLM)
    m = _manifest(out)
    assert m["kind"] == "LLMDEndpoint" and m["spec"]["surgeOnUpdate"] is False


def test_a_small_model_on_llm_d_keeps_the_default(new_model):  # noqa: F811
    small = llama()
    small.params = int(8e9)
    _, out, _ = new_model(["--tier", "llm-d"], small, STOCKHOLM)
    assert "surgeOnUpdate" not in _manifest(out)["spec"]
