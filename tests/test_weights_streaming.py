"""A model in the S3 cache is streamed into GPU memory instead of downloaded.

A 626 GB checkpoint downloaded to the node's disk on every start needs a disk
that large on every GPU node and dominates the cold start. vLLM's Run:ai Model
Streamer (`--load-format runai_streamer`, shipped in the vLLM image) reads the
weights from `s3://...` straight into GPU memory.

- Cache layout for streaming: `s3://<model cache>/weights/<org>/<model>/` holds
  the repo's files as they are; `weights/.complete/<org>/<model>.json` says the
  copy is complete. Separate from `hf/`, which holds Hugging Face's own cache
  layout for the copy-to-disk path (so that path never copies a streamed model).
- `streamFromCache: true` on an endpoint makes vLLM load from there. Off by
  default; a model that does not set it is served exactly as before.
- Model pods may read `weights/` and still write nothing.
- new-model sets the field when the model is in the cache, and says how to
  put it there when it is large and is not.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from recommend_instance import cache, catalog, cli
from recommend_instance.model import ModelSpec
from new_model_output import manifest as _show_manifest, manifest_text as _show_manifest_text  # noqa: E402,F401

from shell_helpers import function as _function

ROOT = Path(__file__).resolve().parents[1]
RGDS = {name: ROOT / f"platform/config/kro/{name}.yaml" for name in ("vllm-endpoint", "llmd-endpoint", "llmd-disagg-endpoint")}
STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}

BUCKET = 'platformConfig.data.?modelCacheBucket.orValue("")'
STREAMING = f'schema.spec.streamFromCache && {BUCKET} != ""'
MODEL_PATH_EXPR = f'({STREAMING} ? "s3://" + {BUCKET} + "/weights/" + schema.spec.model : schema.spec.model)'
# Distributed streaming: every GPU reads only its part of the files (without
# it 8 GPUs read a 626 GB checkpoint 8 times, live on 2026-12-03).
# Distributed streaming (each GPU reads only its part) only with more than one
# GPU in the pod: with one there is nothing to share, and a single-GPU model
# streamed with it crash-looped (E2E, 2026-12-09: SmolLM2 on a shared GPU,
# which loaded fine before the flag was added on 2026-12-04).
def load_format_piece(gpus: str) -> str:
    return (f'+ ({STREAMING} ? ["--load-format", "runai_streamer"] + ({gpus} > 1 ? '
            f'["--model-loader-extra-config", \'{{"distributed":true}}\'] : []) : [])')


# MultiNodeEndpoint: always several GPUs (one or more per node, two or more
# nodes), so always distributed.
LOAD_FORMAT_PIECE = (f'+ ({STREAMING} ? ["--load-format", "runai_streamer", '
                     f'"--model-loader-extra-config", \'{{"distributed":true}}\'] : [])')

GPUS = {"vllm-endpoint": ["schema.spec.gpuCount"], "llmd-endpoint": ["schema.spec.gpuCount"],
        "llmd-disagg-endpoint": ["(schema.spec.prefillGpuCount > 0 ? schema.spec.prefillGpuCount : schema.spec.gpuCount)",
                                 "(schema.spec.decodeGpuCount > 0 ? schema.spec.decodeGpuCount : schema.spec.gpuCount)"]}


def _containers(text: str) -> list[dict]:
    rgd = yaml.safe_load(text)
    out = []
    for res in rgd["spec"]["resources"]:
        tpl = res.get("template") or {}
        if tpl.get("kind") == "Deployment":
            out += [c for c in tpl["spec"]["template"]["spec"]["containers"] if c.get("command") == ["vllm", "serve"]]
    return out


def _flat(expr: str) -> str:
    return " ".join(w for w in expr.split() if w != "│")


class TestServingTiers:
    @pytest.mark.parametrize("name", RGDS)
    def test_the_field_is_off_by_default(self, name):
        spec = yaml.safe_load(RGDS[name].read_text(encoding="utf-8"))["spec"]["schema"]["spec"]
        assert spec["streamFromCache"] == "boolean | default=false"

    @pytest.mark.parametrize("name", RGDS)
    def test_the_model_path_is_the_cache_when_streaming(self, name):
        containers = _containers(RGDS[name].read_text(encoding="utf-8"))
        assert len(containers) == len(GPUS[name])
        for c, gpus in zip(containers, GPUS[name]):
            args = _flat(c["args"])
            assert args.startswith("${[" + MODEL_PATH_EXPR + ",")
            assert '"--served-model-name", schema.spec.model' in args, "callers keep using the model id"
            assert load_format_piece(gpus) in args, "distributed streaming only with more than one GPU"

    @pytest.mark.parametrize("name", RGDS)
    def test_a_model_that_does_not_stream_gets_the_same_flags_as_before(self, name):
        from test_model_coverage import LAYOUT_PIECES, ROLE_LAYOUT_PIECES, TP_PIECE
        old = subprocess.run(["git", "show", f"v2026.12.1:{RGDS[name].relative_to(ROOT)}"],
                             capture_output=True, text=True, check=True, cwd=ROOT).stdout
        for new_c, old_c in zip(_containers(RGDS[name].read_text(encoding="utf-8")), _containers(old), strict=True):
            stripped = _flat(new_c["args"]).replace(MODEL_PATH_EXPR, "schema.spec.model", 1)
            old_args = _flat(old_c["args"])
            # Disaggregated pools may carry their own TP/DP/expert layout and
            # role-specific flags; the rest of the command is unchanged.
            stripped = TP_PIECE.sub('"--max-model-len"', stripped)
            # A shared VLLMEndpoint asks for one share of the GPU (test_shared_gpu_memory.py);
            # any other model keeps 0.9.
            stripped = stripped.replace('(schema.spec.shared ? "0.22" : "0.9")', '"0.9"')
            old_args = TP_PIECE.sub('"--max-model-len"', old_args)
            for piece in [*LAYOUT_PIECES, *ROLE_LAYOUT_PIECES, *(load_format_piece(g) for g in GPUS[name])]:
                stripped = stripped.replace(" " + piece, "")
            assert stripped == old_args


class TestModelPodsAccess:
    def _policy(self) -> str:
        text = (ROOT / "terraform/30.eks/30.cluster/capabilities.tf").read_text(encoding="utf-8")
        m = re.search(r'resource "aws_iam_role_policy" "inference_worker_s3_cache" \{\n.*?\n\}\n', text, flags=re.S)
        assert m
        return "\n".join(ln for ln in m.group(0).splitlines() if not ln.lstrip().startswith("#"))

    def test_they_may_read_and_list_the_streaming_layout(self):
        policy = self._policy()
        assert '${aws_s3_bucket.model_cache[0].arn}/weights/*"' in policy
        prefixes = re.search(r'"s3:prefix" = \[([^\]]*)\]', policy).group(1)
        assert '"weights/*"' in prefixes

    def test_they_still_write_nothing(self):
        granted = " ".join(re.findall(r"^\s*Action\s*=\s*(.+)$", self._policy(), flags=re.M))
        assert set(re.findall(r"s3:[A-Za-z*]+", granted)) == {"s3:GetObject", "s3:ListBucket"}


class _S3:
    def __init__(self, keys=(), error=None):
        self.keys, self.error, self.calls = set(keys), error, []

    def head_object(self, Bucket, Key):
        self.calls.append((Bucket, Key))
        if self.error is not None:
            raise self.error
        if Key not in self.keys:
            err = Exception("Not Found")
            err.response = {"Error": {"Code": "404"}}
            raise err
        return {}


class TestCacheCheck:
    def test_the_marker_path(self):
        assert cache.complete_marker_key("Amazon-FMR/Ergo") == "weights/.complete/Amazon-FMR/Ergo.json"

    def test_a_complete_copy_is_found(self):
        s3 = _S3(keys={"weights/.complete/org/m.json"})
        assert cache.weights_cached("b", "org/m", client=s3) is True
        assert s3.calls == [("b", "weights/.complete/org/m.json")]

    def test_a_missing_marker_means_not_cached(self):
        assert cache.weights_cached("b", "org/m", client=_S3()) is False

    def test_any_other_answer_means_unknown(self):
        assert cache.weights_cached("b", "org/m", client=_S3(error=RuntimeError("no credentials"))) is None


def big() -> ModelSpec:
    return ModelSpec(model_id="org/big", params=int(200e9), num_layers=80, hidden_size=8192, num_heads=64,
                     num_kv_heads=8, head_dim=128, vocab_size=128256, max_position=131072,
                     architecture="LlamaForCausalLM")


def small() -> ModelSpec:
    return ModelSpec(model_id="org/small", params=int(8e9), num_layers=32, hidden_size=4096, num_heads=32,
                     num_kv_heads=8, head_dim=128, vocab_size=128256, max_position=131072,
                     architecture="LlamaForCausalLM")


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    checked = []

    def run(argv, spec, *, bucket="my-cache", cached=True):
        if bucket is None:
            monkeypatch.delenv(cache.BUCKET_ENV, raising=False)
        else:
            monkeypatch.setenv(cache.BUCKET_ENV, bucket)
        monkeypatch.setattr(cache, "weights_cached",
                            lambda b, m, client=None: checked.append((b, m)) or cached)
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _token: spec)
        monkeypatch.setattr(cli, "detect_region", lambda explicit: explicit or "us-east-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda _r, _f, _v: (dict(STATIC_PRICES), "static catalog"))
        try:
            code = cli.main([spec.model_id, *argv, "--show-manifest"])
        except SystemExit as e:
            out, err = capsys.readouterr()
            return (e.code, out, err) if isinstance(e.code, int) else (1, out, err + str(e.code))
        out, err = capsys.readouterr()
        return code, out, err

    run.checked = checked
    return run


def _manifest(out: str) -> dict:
    return _show_manifest(out)


class TestNewModel:
    def test_a_cached_model_is_streamed(self, new_model):
        code, out, err = new_model([], big())
        assert code == 0, out + err
        spec = _manifest(out)["spec"]
        assert spec["streamFromCache"] is True
        assert "hfCacheSize" not in spec, "nothing is staged on the node's disk"
        assert new_model.checked == [("my-cache", "org/big")]

    def test_a_large_model_that_is_not_cached_gets_the_command_to_cache_it(self, new_model):
        _, out, _ = new_model([], big(), cached=False)
        assert "streamFromCache" not in _manifest(out)["spec"]
        assert "./platformctl cache-model org/big" in " ".join(w for w in out.split() if w != "│")

    def test_a_small_model_that_is_not_cached_gets_no_advice(self, new_model):
        _, out, _ = new_model([], small(), cached=False)
        assert "cache-model" not in out

    def test_without_a_known_bucket_nothing_is_checked(self, new_model):
        _, out, _ = new_model([], big(), bucket=None)
        assert "streamFromCache" not in _manifest(out)["spec"] and new_model.checked == []

    def test_when_the_cache_cannot_be_checked_it_says_so(self, new_model):
        _, out, _ = new_model([], big(), cached=None)
        assert "streamFromCache" not in _manifest(out)["spec"]
        assert "could not check" in out

    def test_no_stream_keeps_the_download(self, new_model):
        _, out, _ = new_model(["--no-stream"], big())
        assert "streamFromCache" not in _manifest(out)["spec"] and new_model.checked == []


def test_new_model_is_told_the_clusters_cache_bucket(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "kubectl").write_text(
        '#!/bin/sh\ncase "$*" in *"get configmap platform-config"*) printf "dev-123-model-cache" ;; *) exit 1 ;; esac\n')
    (bin_dir / "kubectl").chmod(0o755)
    fake = tmp_path / "recommend-instance.py"
    fake.write_text('import os\nprint("BUCKET=" + os.environ.get("PLATFORM_MODEL_CACHE_BUCKET", ""))\n')
    script = (f'set -euo pipefail\nTF_DIR="{tmp_path}"\nLIB_DIR="{tmp_path}"\nCLUSTER_STAGE=x\n'
              f'ACTIVE_ENV_FILE="{tmp_path}/none"\nneed(){{ :; }}\ndie(){{ echo "DIE $*"; exit 1; }}\n'
              'resolve_env(){ echo dev; }\ntfvar_kubernetes_version(){ :; }\ncluster_of(){ echo ai-platform-dev; }\n'
              'pin_region(){ export AWS_REGION=eu-central-1; }\n'
              # The context check compares the cluster's region with AWS_REGION:
              # it must be the env's, not whatever the shell had.
              '_context_is_cluster(){ [ "$1" = dev ] && [ "$2" = ai-platform-dev ] && [ "$AWS_REGION" = eu-central-1 ]; }\n'
              + _function("model_cache_bucket") + _function("env_source") + 'warn(){ echo "WARN $*" >&2; }\n'
              + _function("cmd_new_model") + "cmd_new_model org/m\n")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "AWS_REGION": "us-east-1"}
    env.pop("PLATFORM_MODEL_CACHE_BUCKET", None)
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "BUCKET=dev-123-model-cache" in r.stdout


def test_an_unreachable_cluster_is_said_not_taken_for_no_cache(tmp_path):
    """Live (2026-12-08): the env's cluster was gone (kubectl: "no such host"),
    the lookup's error was swallowed, and new-model said Ergo would download
    from Hugging Face and should be cached, while its cache bucket held it."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "kubectl").write_text(
        '#!/bin/sh\necho "Unable to connect to the server: dial tcp: lookup x.eks.amazonaws.com: no such host" >&2\n'
        'exit 1\n')
    (bin_dir / "kubectl").chmod(0o755)
    fake = tmp_path / "recommend-instance.py"
    fake.write_text('import os\nprint("RAN BUCKET=" + os.environ.get("PLATFORM_MODEL_CACHE_BUCKET", ""))\n')
    script = (f'set -euo pipefail\nTF_DIR="{tmp_path}"\nLIB_DIR="{tmp_path}"\nCLUSTER_STAGE=x\n'
              f'ACTIVE_ENV_FILE="{tmp_path}/none"\nneed(){{ :; }}\ndie(){{ echo "DIE $*"; exit 1; }}\n'
              'resolve_env(){ echo dev; }\ntfvar_kubernetes_version(){ :; }\ncluster_of(){ echo ai-platform-dev; }\n'
              'pin_region(){ :; }\n_context_is_cluster(){ return 0; }\n'
              + _function("model_cache_bucket") + _function("env_source") + 'warn(){ echo "WARN $*" >&2; }\n'
              + _function("cmd_new_model") + "cmd_new_model org/m\n")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    env.pop("PLATFORM_MODEL_CACHE_BUCKET", None)
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0 and "RAN BUCKET=" in r.stdout, r.stdout + r.stderr
    assert "WARN cannot reach" in r.stderr and "ai-platform-dev" in r.stderr and "no such host" in r.stderr, r.stderr


class TestEngineStartTimeout:
    """vLLM's front end waits VLLM_ENGINE_READY_TIMEOUT_S (600 s) for its engine
    processes, which load the weights first; a large model loading longer
    restarted forever (Ergo, live on 2026-12-03)."""

    def test_a_large_model_gets_an_hour(self, new_model):
        spec = _manifest(new_model([], big(), cached=True)[1])["spec"]
        # plus the streamer's tuned settings (test_streamer_tuning.py)
        streamer = {k: v for k, v, _ in cache.streamer_env(10**6)}
        assert spec["extraEnv"] == {cache.ENGINE_READY_TIMEOUT_ENV: str(cache.ENGINE_READY_TIMEOUT_S), **streamer}

    def test_a_small_model_keeps_vllms_default(self, new_model):
        assert "extraEnv" not in _manifest(new_model([], small(), cached=False)[1])["spec"]

    def test_the_llm_d_kinds_get_it_too(self, new_model):
        # The llm-d kinds have extraEnv since 2026-12-05 (scale to zero for models
        # with a recipe environment): a large model gets its engine timeout there too.
        m = _manifest(new_model(["--tier", "llm-d"], big(), cached=True)[1])
        assert m["kind"] == "LLMDEndpoint"
        assert m["spec"]["extraEnv"]["VLLM_ENGINE_READY_TIMEOUT_S"] == "3600"

    @pytest.mark.parametrize("tier, kind", [("llm-d", "LLMDEndpoint"), ("llm-d-disagg", "LLMDDisaggEndpoint")])
    def test_every_streamed_kind_gets_the_streamer_settings(self, new_model, tier, kind, monkeypatch):
        # All four serving kinds have extraEnv; the disaggregated one was left
        # out of the tuning in the belief that it had none. It needs a PD
        # recipe, so give the site a minimal one for this model.
        if tier == "llm-d-disagg":
            from recommend_instance import vllm_recipes
            from test_disagg_recipe import BASE_DOC, PD_DOC
            base = {**BASE_DOC, "hf_id": "org/big",
                    "model": {"model_id": "org/big", "base_args": [], "base_env": {}}}
            monkeypatch.setattr(vllm_recipes, "_fetch", lambda url: (
                base if url.endswith("/org/big.json")
                else PD_DOC if url.endswith("/strategies/pd_cluster.json") else None))
            vllm_recipes.clear_cache()
        m = _manifest(new_model(["--tier", tier], big(), cached=True)[1])
        assert m["kind"] == kind
        assert m["spec"]["extraEnv"]["RUNAI_STREAMER_OBJ_CONCURRENCY"] == str(cache.STREAMER_CLIENTS)
