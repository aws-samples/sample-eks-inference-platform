"""A recipe's image is pinned to the build new-model checked, and the recipe's
options are checked against that build.

Found live (us-west-2, 2026-12-16): the recipe for Amazon-FMR/Ergo names the
tag vllm/vllm-openai:amazon-fmr-ergo. The tag was rebuilt on 2026-12-13 and
the new build rejects options the recipe passes (`--draft-kv-pool` on H200
and B300; the `flashinfer_balanced_decode` and `flash_attn_balanced_decode`
keys of `--attention-config` on B300): every pod stopped at argument parsing.
Without those three, the same build served on both GPUs. Its CUDA is 13.0,
which the nodes' driver (580) serves itself; the platform's forward
compatibility path put the image's older driver library first (CUDA error 803).
"""
from __future__ import annotations

import json

import pytest

from recommend_instance import image_check, image_registry
from recommend_instance.recipes import CUDA_COMPAT_LD_LIBRARY_PATH, Layout, Recipe

# conftest stubs the registry for every test; the registry tests use the real one.
REAL_RESOLVE = image_registry.resolve
TAG = "vllm/vllm-openai:amazon-fmr-ergo"
DIGEST = "sha256:" + "5f3a0b" + "0" * 58
INDEX = {
    "image": TAG, "digest": DIGEST, "cuda_version": "13.0.3", "vllm_commit": "11a5d8c",
    "options": ["--attention-backend", "--attention-config", "--enable-prefix-caching", "--max-num-seqs",
                "--moe-backend", "--speculative-config", "--tensor-parallel-size"],
    "config_keys": {"--attention-config": ["disable_flashinfer_q_quantization", "use_trtllm_attention"]},
}


def _recipe(**kw) -> Recipe:
    attention = json.dumps({"disable_flashinfer_q_quantization": True, "use_trtllm_attention": True,
                            "flashinfer_balanced_decode": True, "flash_attn_balanced_decode": True},
                           separators=(",", ":"))
    base = dict(
        architecture="ErgoForCausalLM", source="https://recipes.vllm.ai/Amazon-FMR/Ergo", checked="2026-12-15",
        image=TAG,
        extra_args=("--enable-prefix-caching", "--draft-kv-pool"),
        extra_env=(("VLLM_USE_RUST_FRONTEND", "1"), ("LD_LIBRARY_PATH", CUDA_COMPAT_LD_LIBRARY_PATH)),
        layouts={"B300 288GB": Layout(tp=8, dp=1, extra_args=(
            "--moe-backend", "deep_gemm_mega_moe", "--attention-config", attention, "--max-num-seqs", "64"))},
        speculative=("--speculative-config", '{"method":"dspark"}', "--draft-kv-pool"),
    )
    base.update(kw)
    return Recipe(**base)


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(image_registry, "resolve", lambda ref: image_registry.ImageInfo(DIGEST, "13.0.3"))
    monkeypatch.setattr(image_check, "_load_index", lambda digest: INDEX if digest == DIGEST else None)


class TestPinned:
    def test_the_tag_is_written_with_the_digest_it_was_checked_on(self, registry):
        r = image_check.checked(_recipe())
        assert r.image == f"{TAG}@{DIGEST}"
        assert any("pinned" in n and DIGEST[:19] in n for n in r.notes)

    def test_an_image_already_pinned_keeps_its_digest(self, registry):
        r = image_check.checked(_recipe(image=f"{TAG}@{DIGEST}"))
        assert r.image == f"{TAG}@{DIGEST}"

    def test_a_registry_that_cannot_be_reached_keeps_the_tag_and_says_so(self, monkeypatch):
        monkeypatch.setattr(image_registry, "resolve", lambda ref: None)
        r = image_check.checked(_recipe())
        assert r.image == TAG
        assert any("could not be resolved" in w for w in r.warnings)


class TestOptions:
    def test_options_the_build_rejects_are_left_out(self, registry):
        r = image_check.checked(_recipe())
        b300 = r.layouts["B300 288GB"]
        assert "--draft-kv-pool" not in r.extra_args + r.speculative
        assert r.speculative[:2] == ("--speculative-config", '{"method":"dspark"}')
        assert b300.extra_args[:2] == ("--moe-backend", "deep_gemm_mega_moe")

    def test_config_keys_the_build_rejects_are_removed(self, registry):
        r = image_check.checked(_recipe())
        args = r.layouts["B300 288GB"].extra_args
        config = json.loads(args[args.index("--attention-config") + 1])
        assert config == {"disable_flashinfer_q_quantization": True, "use_trtllm_attention": True}
        assert not r.warnings

    def test_an_options_value_stays_with_it(self, registry):
        r = image_check.checked(_recipe())
        assert r.layouts["B300 288GB"].extra_args[-2:] == ("--max-num-seqs", "64")

    def test_a_build_without_a_probe_is_not_changed_and_says_so(self, monkeypatch):
        monkeypatch.setattr(image_registry, "resolve", lambda ref: image_registry.ImageInfo(DIGEST, "13.0.3"))
        monkeypatch.setattr(image_check, "_load_index", lambda digest: None)
        r = image_check.checked(_recipe())
        assert "--draft-kv-pool" in r.extra_args
        assert any("not checked" in w for w in r.warnings)

    def test_the_no_form_of_an_option_counts_as_accepted(self, monkeypatch):
        index = dict(INDEX, options=[*INDEX["options"], "--enable-batch-sharded-sampling"])
        monkeypatch.setattr(image_registry, "resolve", lambda ref: image_registry.ImageInfo(DIGEST, "13.0.3"))
        monkeypatch.setattr(image_check, "_load_index", lambda digest: index)
        r = image_check.checked(_recipe(extra_args=("--no-enable-batch-sharded-sampling",)))
        assert r.extra_args == ("--no-enable-batch-sharded-sampling",)


class TestCudaCompatibility:
    def test_an_image_the_nodes_driver_serves_gets_no_compat_path(self, registry):
        r = image_check.checked(_recipe())
        assert "LD_LIBRARY_PATH" not in dict(r.extra_env)
        assert dict(r.extra_env)["VLLM_USE_RUST_FRONTEND"] == "1"

    def test_an_image_newer_than_the_driver_keeps_it(self, monkeypatch):
        monkeypatch.setattr(image_registry, "resolve", lambda ref: image_registry.ImageInfo(DIGEST, "13.2.1"))
        monkeypatch.setattr(image_check, "_load_index", lambda digest: None)
        r = image_check.checked(_recipe())
        assert dict(r.extra_env)["LD_LIBRARY_PATH"] == CUDA_COMPAT_LD_LIBRARY_PATH

    def test_an_unknown_cuda_version_keeps_it_and_says_so(self, monkeypatch):
        monkeypatch.setattr(image_registry, "resolve", lambda ref: image_registry.ImageInfo(DIGEST, ""))
        monkeypatch.setattr(image_check, "_load_index", lambda digest: INDEX)
        r = image_check.checked(_recipe())
        assert dict(r.extra_env)["LD_LIBRARY_PATH"] == CUDA_COMPAT_LD_LIBRARY_PATH
        assert any("CUDA version could not be read" in w for w in r.warnings)

    def test_a_recipes_own_library_path_is_kept(self, registry):
        r = image_check.checked(_recipe(extra_env=(("LD_LIBRARY_PATH", "/opt/own"),)))
        assert dict(r.extra_env)["LD_LIBRARY_PATH"] == "/opt/own"


class TestRegistry:
    """The registry's token flow (Docker Hub and any OCI registry) without the network."""

    def test_docker_hub_reference(self):
        assert image_registry.split_ref(TAG) == ("registry-1.docker.io", "vllm/vllm-openai", "amazon-fmr-ergo")
        assert image_registry.split_ref("nginx") == ("registry-1.docker.io", "library/nginx", "latest")
        assert image_registry.split_ref("public.ecr.aws/x/y:1@" + DIGEST) == ("public.ecr.aws", "x/y", DIGEST)

    def test_resolve_follows_the_token_challenge_and_reads_cuda(self, monkeypatch):
        calls = []
        config = {"config": {"Env": ["PATH=/bin", "CUDA_VERSION=13.0.3"]}}
        index = {"mediaType": "application/vnd.oci.image.index.v1+json",
                 "manifests": [{"digest": "sha256:arm", "platform": {"architecture": "arm64", "os": "linux"}},
                               {"digest": "sha256:amd", "platform": {"architecture": "amd64", "os": "linux"}}]}

        def http(url, headers):
            calls.append(url)
            if "token" in url:
                return 200, {}, json.dumps({"token": "t"}).encode()
            if not headers.get("Authorization"):
                return 401, {"www-authenticate": 'Bearer realm="https://auth.example/token",'
                                                 'service="registry",scope="repository:vllm/vllm-openai:pull"'}, b""
            if url.endswith("/manifests/amazon-fmr-ergo"):
                return 200, {"docker-content-digest": DIGEST}, json.dumps(index).encode()
            if url.endswith("/manifests/sha256:amd"):
                return 200, {}, json.dumps({"config": {"digest": "sha256:cfg"}}).encode()
            if url.endswith("/blobs/sha256:cfg"):
                return 200, {}, json.dumps(config).encode()
            return 404, {}, b""
        monkeypatch.setattr(image_registry, "_http", http)
        monkeypatch.setattr(image_registry, "resolve", REAL_RESOLVE)
        image_registry.clear_cache()
        info = image_registry.resolve(TAG)
        assert info == image_registry.ImageInfo(DIGEST, "13.0.3")
        assert calls[1].startswith("https://auth.example/token?") and "scope=repository" in calls[1]

    def test_a_registry_error_is_none(self, monkeypatch):
        monkeypatch.setattr(image_registry, "_http", lambda url, headers: (500, {}, b""))
        monkeypatch.setattr(image_registry, "resolve", REAL_RESOLVE)
        image_registry.clear_cache()
        assert image_registry.resolve(TAG) is None


class TestTheSavedProbes:
    def test_every_saved_probe_is_well_formed(self):
        for path in image_check.INDEX_DIR.glob("*.json"):
            doc = json.loads(path.read_text(encoding="utf-8"))
            assert path.stem == doc["digest"].removeprefix("sha256:")
            assert doc["options"] and all(o.startswith("--") for o in doc["options"])


class TestTheOperatorsImage:
    def test_vllm_image_checks_the_recipe_against_that_image(self, monkeypatch):
        from recommend_instance import recipes, vllm_recipes
        other = "vllm/vllm-openai@sha256:" + "c" * 64
        index = dict(INDEX, digest="sha256:" + "c" * 64, options=[*INDEX["options"], "--draft-kv-pool"])
        monkeypatch.setattr(image_registry, "resolve", lambda ref: image_registry.ImageInfo(
            ref.split("@", 1)[1] if "@" in ref else DIGEST, "13.2.1"))
        monkeypatch.setattr(image_check, "_load_index",
                            lambda digest: index if digest == index["digest"] else INDEX if digest == DIGEST else None)
        recipe = recipes.recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo")
        assert "--draft-kv-pool" not in recipe.speculative          # the recipe's tag rejects it
        again = vllm_recipes.for_image("Amazon-FMR/Ergo", other)
        assert "--draft-kv-pool" in again.speculative               # the operator's image accepts it
        assert recipes.recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo") is again


class TestRegistryEdges:
    def test_a_registry_without_a_digest_header_gets_the_bodys_sha256(self, monkeypatch):
        import hashlib
        body = json.dumps({"config": {"digest": "sha256:cfg"}}).encode()
        monkeypatch.setattr(image_registry, "_http", lambda url, headers: (
            (200, {}, body) if "/manifests/" in url else (404, {}, b"")))
        monkeypatch.setattr(image_registry, "resolve", REAL_RESOLVE)
        image_registry.clear_cache()
        info = image_registry.resolve("public.ecr.aws/x/y:1")
        assert info.digest == "sha256:" + hashlib.sha256(body).hexdigest()

    def test_a_challenge_without_a_repository_scope_asks_for_one(self, monkeypatch):
        urls = []
        monkeypatch.setattr(image_registry, "_http", lambda url, headers: (urls.append(url), (200, {}, b'{"token":"t"}'))[1])
        s = image_registry._Session("public.ecr.aws", "docker/library/python")
        assert s._authenticate('Bearer realm="https://public.ecr.aws/token/",service="public.ecr.aws",scope="aws"')
        assert "scope=repository%3Adocker%2Flibrary%2Fpython%3Apull" in urls[0]

    def test_the_token_is_not_sent_to_another_host(self):
        import urllib.request
        req = urllib.request.Request("https://registry.example/v2/x/blobs/sha256:a",
                                     headers={"Authorization": "Bearer t"})
        new = image_registry._NoTokenToAnotherHost().redirect_request(
            req, None, 307, "", {}, "https://store.example/signed?sig=1")
        assert "Authorization" not in new.headers
        same = image_registry._NoTokenToAnotherHost().redirect_request(
            req, None, 307, "", {}, "https://registry.example/other")
        assert same.headers.get("Authorization") == "Bearer t"
