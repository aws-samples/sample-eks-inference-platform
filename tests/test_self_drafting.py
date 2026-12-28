"""Speculative decoding the model does itself is always used.

ZAYA1.5-8B-Diffusion (2026-12-19) decodes with single_forward: the model
drafts in its own forward pass ("one forward pass verifies the previous drafts
and proposes the next 7"), no draft model, no draft pass. Its recipe keeps it
under spec_decoding.modes (default_mode single_forward) without args of its
own, so new-model read no speculative decoding at all, and the trending check
found the card's --speculative-config missing from the manifest.

Such a method is the decoding the model was trained for: it is used unless
--speculative off, whatever the load, and not priced (nothing measured): the
speed estimate is the plain decoding's and the note says so.

The fixture is the recipe as recipes.vllm.ai served it on 2026-12-19.
"""
# ruff: noqa: F811  (new_model is a fixture imported from test_recipe_gpu_types)
from __future__ import annotations

import json
from pathlib import Path

import pytest

from recommend_instance import recipes, speculative, vllm_recipes
from recommend_instance.model import ModelSpec
from new_model_output import manifest as _manifest
from test_recipe_gpu_types import new_model  # noqa: F401

DOC = Path(__file__).resolve().parent / "fixtures/vllm_recipes/site/Zyphra/ZAYA1.5-8B-Diffusion.json"
SINGLE_FORWARD = ("--speculative-config", '{"method":"single_forward"}')


def zaya() -> ModelSpec:
    return ModelSpec(model_id="Zyphra/ZAYA1.5-8B-Diffusion", params=int(8.8e9), num_layers=40, hidden_size=2048,
                     num_heads=8, num_kv_heads=2, head_dim=128, vocab_size=262272, max_position=131072,
                     architecture="ZayaForCausalLM", is_moe=True, num_experts=16, active_experts=1,
                     active_params=int(1.3e9))


def test_a_features_default_mode_is_read():
    r = vllm_recipes.from_json(json.loads(DOC.read_text(encoding="utf-8")), "Zyphra/ZAYA1.5-8B-Diffusion")
    assert r.speculative == SINGLE_FORWARD
    assert speculative.self_drafting(r)


def test_a_draft_model_is_not_self_drafting():
    r = recipes.Recipe(architecture="x", source="", checked="",
                       speculative=("--speculative-config", '{"method":"eagle3","model":"org/draft"}'))
    assert not speculative.self_drafting(r)


@pytest.mark.parametrize("users", ["1", "64"])
def test_used_at_any_load_and_said_unpriced(new_model, users):
    code, out, err = new_model(["--users", users, "--verbose"], zaya())
    assert code == 0, out + err
    extra = _manifest(out)["spec"]["extraArgs"]
    i = extra.index("--speculative-config")
    assert json.loads(extra[i + 1]) == {"method": "single_forward"}
    assert "single_forward, the model drafting in its own forward pass" in " ".join(
        w for w in (out + err).split() if w != "│")


def test_off_when_asked(new_model):
    code, out, err = new_model(["--speculative", "off"], zaya())
    assert code == 0, out + err
    assert "--speculative-config" not in (_manifest(out)["spec"].get("extraArgs") or [])
