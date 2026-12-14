"""A recipe from recipes.vllm.ai cannot run code of its own choosing in a model pod.

new-model writes a recipe's image, vLLM flags and environment into the
manifest it deploys (`--deploy --yes` asks nothing). Their syntax was checked,
not what they do: a recipe that was tampered with could name an image from any
registry, or set LD_PRELOAD, PYTHONPATH or a plugin list, and the model pod
would run that code with its S3 read role and the Hugging Face token.

A recipe is now used only when its image comes from the vLLM project's
repositories on Docker Hub and it sets none of the variables that load code.
Otherwise new-model says why and applies no recipe; `--vllm-image` still
chooses an image on purpose.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from recommend_instance import recipes, vllm_recipes

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "vllm_recipes"
MODEL = "Qwen/Qwen4-35B-A3B"
ARCH = "Qwen4MoeForConditionalGeneration"


def _fixture() -> dict:
    return json.loads((FIXTURES / (MODEL.replace("/", "__") + ".json")).read_text(encoding="utf-8"))


def _site(monkeypatch, doc: dict) -> None:
    vllm_recipes.clear_cache()
    monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: doc if url.endswith(f"{MODEL}.json") else None)


@pytest.mark.parametrize("image", ["vllm/vllm-openai:qwen4", "docker.io/vllm/vllm-openai:v0.40.0",
                                   "vllm/vllm-openai@sha256:" + "a" * 64])
def test_an_image_of_the_vllm_project_is_used(image):
    assert vllm_recipes.trusted_recipe_image(image)


@pytest.mark.parametrize("image", [
    "egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun-tmp/vllm:sail-qwen4-35b-a3b",
    "quay.io/ascend/vllm-ascend:qwen4-35b-a3b", "attacker/vllm-openai:latest", "vllmx/vllm-openai:1",
    "docker.io/attacker/vllm:1", "registry.example.com/vllm/vllm-openai:1"])
def test_an_image_from_anywhere_else_is_not(image):
    assert not vllm_recipes.trusted_recipe_image(image)


def test_the_recorded_recipe_is_still_used(monkeypatch):
    _site(monkeypatch, _fixture())
    r = recipes.recipe_for(ARCH, MODEL)
    assert r is not None and r.image == "vllm/vllm-openai:qwen4"
    assert vllm_recipes.lookup_note(MODEL) == ""


def test_a_recipe_with_an_image_from_another_registry_is_not_applied(monkeypatch):
    doc = _fixture()
    doc["model"]["docker_image"] = {"nvidia": "docker.io/attacker/vllm:1"}
    _site(monkeypatch, doc)
    assert recipes.recipe_for(ARCH, MODEL) is None
    note = vllm_recipes.lookup_note(MODEL)
    assert "docker.io/attacker/vllm:1" in note and "no recipe applied" in note and "--vllm-image" in note


@pytest.mark.parametrize("name", ["LD_PRELOAD", "LD_AUDIT", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME",
                                  "PYTHONUSERBASE", "VLLM_PLUGINS", "SOMETHING_PLUGINS", "BASH_ENV"])
@pytest.mark.parametrize("where", ["base_env", "variant"])
def test_a_recipe_that_sets_a_variable_that_loads_code_is_not_applied(monkeypatch, name, where):
    doc = copy.deepcopy(_fixture())
    if where == "base_env":
        doc["model"].setdefault("base_env", {})[name] = "/tmp/x"
    else:                                      # whichever variant new-model picks
        for variant in doc["variants"].values():
            variant.setdefault("extra_env", {})[name] = "/tmp/x"
    _site(monkeypatch, doc)
    assert recipes.recipe_for(ARCH, MODEL) is None
    note = vllm_recipes.lookup_note(MODEL)
    assert name in note and "no recipe applied" in note


def test_ordinary_tuning_variables_are_kept(monkeypatch):
    doc = _fixture()
    doc["model"].setdefault("base_env", {}).update({"NCCL_CUMEM_ENABLE": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    _site(monkeypatch, doc)
    r = recipes.recipe_for(ARCH, MODEL)
    assert r is not None and dict(r.extra_env)["NCCL_CUMEM_ENABLE"] == "0"
