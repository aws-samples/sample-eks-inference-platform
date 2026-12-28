"""Pytest path setup.

The code under test lives next to the operational tooling rather than in an
installed package, so make the three import roots importable without a build
step:

  * ops/lib                                    -> sweep_env, recommend_instance/*
  * platform/services/cluster-dashboard/scripts -> fix_command_policy

Run from the repo root with: python3 -m pytest
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

for rel in (
    "ops/lib",
    "platform/services/cluster-dashboard/scripts",
):
    p = os.path.join(REPO_ROOT, rel)
    if p not in sys.path:
        sys.path.insert(0, p)


from pathlib import Path  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_ec2_offerings(monkeypatch):
    """new-model reads the region's instance-type offerings from EC2. No test
    may reach AWS by accident: every test starts with "unknown" (None) and the
    region filter off; a test that wants a region list sets its own."""
    try:
        from recommend_instance import catalog, cli
    except ImportError:
        yield
        return
    monkeypatch.setattr(cli, "resolve_offerings", lambda *a, **k: None, raising=False)
    # Nor the account's EC2 vCPU quotas (quotas.check): unknown, so nothing is said.
    from recommend_instance import quotas
    monkeypatch.setattr(quotas, "check", lambda *a, **k: None)
    monkeypatch.setattr(catalog, "_REGION_OFFERINGS", None, raising=False)
    yield


SITE_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "vllm_recipes" / "site"
# Hugging Face's answers new-model needs beyond what a test's ModelSpec says.
HF_FIXTURES = {
    # The Ergo recipe's DSpark draft: one 6.5 GB safetensors file.
    "https://huggingface.co/api/models/Amazon-FMR/Ergo-dspark?blobs=true":
        {"siblings": [{"rfilename": "model.safetensors", "size": 6_500_000_000}]},
}




def _registry_fixtures():
    from ergo_build import ERGO_BUILD
    from recommend_instance.image_registry import ImageInfo
    return {"vllm/vllm-openai:amazon-fmr-ergo": ImageInfo(ERGO_BUILD, "13.0.3")}


class _LazyRegistry(dict):
    def get(self, key, default=None):
        if not self:
            self.update(_registry_fixtures())
        return super().get(key, default)


REGISTRY_FIXTURES = _LazyRegistry()


def _site_fixture(url: str):
    """recipes.vllm.ai as saved under fixtures/vllm_recipes/site/ (the page at
    <site>/<path>.json is site/<path>.json); anything else is a 404."""
    import json
    from recommend_instance.vllm_recipes import SITE
    path = SITE_FIXTURES / url.removeprefix(SITE).lstrip("/")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _hugging_face_fixture(url: str, token=None):
    if url in HF_FIXTURES:
        return HF_FIXTURES[url]
    raise OSError(f"no network in tests: {url}")


@pytest.fixture(autouse=True)
def _no_recipe_site_or_vllm_registry(monkeypatch):
    """new-model reads a model's recipe from recipes.vllm.ai and the platform
    image's model registry from GitHub. No test reaches either by accident:
    the site is the pages saved under fixtures/vllm_recipes/site/ (Ergo's: the
    model the platform was proven with), every other model has no recipe
    there, the registry is unknown (the check is skipped), and the per-model
    cache starts empty. A test that wants something else stubs it."""
    try:
        from recommend_instance import vllm_recipes, vllm_support
    except ImportError:
        yield
        return
    monkeypatch.setattr(vllm_recipes, "_fetch", _site_fixture)
    # Image registries: the Ergo recipe's tag points to its 2026-12-13 build
    # (CUDA 13.0.3, probed under image_flags/); any other image is unreadable.
    from recommend_instance import image_registry
    monkeypatch.setattr(image_registry, "resolve", lambda ref: REGISTRY_FIXTURES.get(ref.split("@", 1)[0]))
    monkeypatch.setattr(vllm_support, "_fetch_registry", lambda tag: None)
    # The draft model's size, which new-model reads from Hugging Face.
    from recommend_instance import model
    monkeypatch.setattr(model, "_http_get_json", _hugging_face_fixture)
    # Text files (the chat template, the model card): unreadable.
    monkeypatch.setattr(model, "_http_get_text", lambda *a, **k: None)
    from recommend_instance import card
    monkeypatch.setattr(card, "_http_get_text", lambda *a, **k: None)
    vllm_recipes.clear_cache()
    vllm_support.clear_cache()
    yield
    vllm_recipes.clear_cache()
    vllm_support.clear_cache()


@pytest.fixture(autouse=True)
def _no_git_push(monkeypatch):
    """--deploy / --undeploy end in `git commit` + `git push` of the working
    tree: run by a test, that commits a fixture model to the real branch and
    ArgoCD deploys it (2026-12-03: a test's org/llama launched a GPU node).
    No test may reach it; a test that reaches it fails."""
    try:
        from recommend_instance import gitops
    except ImportError:
        yield
        return

    def refuse(*_a, **_k):
        pytest.fail("a test reached --deploy/--undeploy (writes workloads/, git commit + push)")

    # deploy_model writes the manifest before it commits: stop it at the door.
    # A test that checks one of them stubs it itself (its stub wins).
    for name in ("deploy_model", "undeploy_model", "_git_commit_push"):
        monkeypatch.setattr(gitops, name, refuse)
    yield
