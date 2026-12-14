"""`platformctl cache-model <hf-id>`: start the copy job in the cluster.

The command renders a ConfigMap with the copy script and a Job, applies them
through the env's own kubectl context, and follows the job. The Job runs in
`inference` under `model-cache-writer`, whose IAM role may write the streaming
layout (weights/*) of the cache bucket and nothing else; the model pods keep
their read-only role. No GPU node, no local disk beyond a scratch directory.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

import cache_model

from shell_helpers import function as _function

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "terraform/30.eks/30.cluster"


def render(model="Amazon-FMR/Ergo", revision="main", bucket="ai-platform-dev-123456789012-model-cache") -> dict:
    return cache_model.render(model, revision, bucket)


def _job(doc: dict) -> dict:
    return next(i for i in doc["items"] if i["kind"] == "Job")


class TestManifest:
    def test_it_ships_the_copy_script_unchanged(self):
        cm = next(i for i in render()["items"] if i["kind"] == "ConfigMap")
        assert cm["metadata"] == {"name": "cache-model-script", "namespace": "inference",
                                  "labels": {"app.kubernetes.io/part-of": "ai-platform"}}
        assert cm["data"]["cache_model_job.py"] == (ROOT / "ops/lib/cache_model_job.py").read_text(encoding="utf-8")

    def test_the_job_runs_as_the_writer_in_inference_on_no_gpu(self):
        job = _job(render())
        assert job["metadata"]["namespace"] == "inference"
        pod = job["spec"]["template"]["spec"]
        assert pod["serviceAccountName"] == "model-cache-writer"
        assert "tolerations" not in pod, "GPU nodes are tainted; the copy never lands on one"
        assert pod["securityContext"]["runAsNonRoot"] is True
        for c in pod["initContainers"] + pod["containers"]:
            assert c["securityContext"] == {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}

    def test_it_is_told_what_to_copy_and_where(self):
        env = {e["name"]: e for e in _job(render(revision="v1.2"))["spec"]["template"]["spec"]["containers"][0]["env"]}
        assert env["MODEL_ID"]["value"] == "Amazon-FMR/Ergo"
        assert env["REVISION"]["value"] == "v1.2"
        assert env["BUCKET"]["value"] == "ai-platform-dev-123456789012-model-cache"
        assert env["HF_TOKEN"]["valueFrom"]["secretKeyRef"] == {"name": "hf-token", "key": "token", "optional": True}

    def test_its_dependency_is_pinned(self):
        init = _job(render())["spec"]["template"]["spec"]["initContainers"][0]
        assert re.search(r"\bboto3==\d+\.\d+\.\d+\b", " ".join(init["args"]))

    def test_a_retry_resumes_and_the_job_cleans_up_after_itself(self):
        spec = _job(render())["spec"]
        assert spec["backoffLimit"] >= 2 and spec["ttlSecondsAfterFinished"] > 0 and spec["activeDeadlineSeconds"] > 0

    def test_the_name_is_a_valid_label_and_differs_by_revision(self):
        a, b = _job(render(revision="main"))["metadata"]["name"], _job(render(revision="v2"))["metadata"]["name"]
        assert a != b
        for name in (a, b, _job(render(model="org/" + "x" * 90))["metadata"]["name"]):
            assert re.fullmatch(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?", name), name

    @pytest.mark.parametrize("model, revision, bucket", [
        ("not a model", "main", "b-ok"), ("org/m", "main\nx", "b-ok"), ("org/m", "main", "Bad_Bucket"),
        ("org/m", "../x", "b-ok"), ("org/m", "main", "b\";x"),
    ])
    def test_unsafe_values_are_refused(self, model, revision, bucket):
        with pytest.raises(ValueError):
            cache_model.render(model, revision, bucket)


class TestWriterRole:
    def _tf(self) -> str:
        return "\n".join(ln for ln in (STAGE / "model-cache-writer.tf").read_text(encoding="utf-8").splitlines()
                         if not ln.lstrip().startswith("#"))

    def test_only_its_service_account_may_assume_it(self):
        tf = self._tf()
        assert '"system:serviceaccount:inference:model-cache-writer"' in tf
        assert re.search(r'resource "kubernetes_service_account" "model_cache_writer"', tf)
        assert 'name      = "model-cache-writer"' in tf and 'namespace = "inference"' in tf

    def test_it_writes_the_streaming_layout_and_nothing_else(self):
        tf = self._tf()
        resources = set(re.findall(r'Resource\s*=\s*"([^"]+)"', tf))
        assert resources == {"${aws_s3_bucket.model_cache[0].arn}/weights/*", "${aws_s3_bucket.model_cache[0].arn}"}
        granted = " ".join(re.findall(r"Action\s*=\s*(\[[^\]]*\]|\"[^\"]*\")", tf, flags=re.S))
        actions = set(re.findall(r"s3:[A-Za-z]+", granted))
        assert actions == {"s3:PutObject", "s3:GetObject", "s3:DeleteObject", "s3:AbortMultipartUpload",
                           "s3:ListMultipartUploadParts", "s3:ListBucket"}
        assert '"s3:prefix" = ["weights/*"]' in tf

    def test_it_exists_with_the_cache(self):
        # The role, its policy and the service account.
        assert len(re.findall(r"count\s*=\s*local\.capabilities\.gitops \? 1 : 0", self._tf())) == 3


class Shell:
    """cmd_cache_model with a fake kubectl that records what it is asked."""

    def __init__(self, tmp_path: Path, *, context_ok=True, bucket="dev-cache", active="", outcome="succeeded",
                 late_reads=0):
        self.dir = tmp_path
        self.calls = tmp_path / "calls"
        self.applied = tmp_path / "applied.json"
        kubectl = tmp_path / "kubectl"
        kubectl.write_text(f'''#!/bin/bash
echo "$*" >> "{self.calls}"
case "$*" in
  *"get job"*"status.active"*) printf '{active}' ;;
  *"get job"*"reason"*) [ "{outcome}" = refused ] && printf 'PodFailurePolicy'; exit 0 ;;
  *"get job"*"conditions"*)
    n=$(cat "{tmp_path}/reads" 2>/dev/null || echo 0); echo $((n + 1)) > "{tmp_path}/reads"
    if [ "$n" -lt {late_reads} ]; then printf '' ; else
      case "{outcome}" in succeeded) printf 'SuccessCriteriaMet Complete' ;; failed) printf 'FailureTarget Failed' ;; refused) printf 'FailureTarget Failed' ;; *) printf '' ;; esac
    fi ;;
  *"apply -f -"*) cat > "{self.applied}" ;;
esac
exit 0
''')
        kubectl.chmod(0o755)
        self.prelude = (f'set -euo pipefail\nLIB_DIR="{ROOT}/ops/lib"\nneed(){{ :; }}\n'
                        'log(){ echo "LOG $*"; }\nok(){ echo "OK $*"; }\nwarn(){ echo "WARN $*" >&2; }\n'
                        'die(){ echo "DIE $*"; exit 1; }\nresolve_env(){ echo dev; }\npin_region(){ :; }\n'
                        'sleep(){ :; }\n'
                        'cluster_of(){ echo ai-platform-dev; }\n'
                        f'_context_is_cluster(){{ {"true" if context_ok else "false"}; }}\n'
                        f'model_cache_bucket(){{ printf "{bucket}"; }}\n')

    def run(self, *argv: str) -> subprocess.CompletedProcess:
        script = self.prelude + _function("cmd_cache_model") + "cmd_cache_model " + " ".join(argv) + "\n"
        # The local repo check reaches no network in a test: a closed port.
        env = {**os.environ, "PATH": f"{self.dir}:{os.environ['PATH']}", "HF_ENDPOINT": "http://127.0.0.1:9"}
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=60)

    def kubectl_calls(self) -> list[str]:
        return self.calls.read_text().splitlines() if self.calls.exists() else []


class TestCommand:
    def test_it_applies_the_job_through_the_envs_context(self, tmp_path):
        sh = Shell(tmp_path)
        r = sh.run("org/m", "--revision", "v1", "--no-wait")
        assert r.returncode == 0, r.stdout + r.stderr
        doc = json.loads(sh.applied.read_text())
        assert _job(doc)["spec"]["template"]["spec"]["containers"][0]["env"][1]["value"] == "v1"
        assert all(c.startswith("--context dev ") for c in sh.kubectl_calls())

    def test_it_refuses_when_the_context_is_another_cluster(self, tmp_path):
        sh = Shell(tmp_path, context_ok=False)
        r = sh.run("org/m")
        assert r.returncode != 0 and "DIE" in r.stdout and sh.kubectl_calls() == []

    def test_it_refuses_without_a_cache_bucket(self, tmp_path):
        r = Shell(tmp_path, bucket="").run("org/m")
        assert r.returncode != 0 and "model cache bucket" in r.stdout

    def test_it_does_not_replace_a_copy_that_is_running(self, tmp_path):
        sh = Shell(tmp_path, active="1")
        r = sh.run("org/m", "--no-wait")
        assert r.returncode != 0 and "already running" in r.stdout
        assert not sh.applied.exists()

    def test_a_finished_job_of_the_same_copy_is_replaced(self, tmp_path):
        sh = Shell(tmp_path)
        sh.run("org/m", "--no-wait")
        calls = sh.kubectl_calls()
        delete = next(i for i, c in enumerate(calls) if "delete job" in c)
        apply = next(i for i, c in enumerate(calls) if "apply -f -" in c)
        assert delete < apply

    def test_a_job_whose_success_is_recorded_late_still_counts(self, tmp_path):
        # The log stream can end before the Job controller records the outcome.
        r = Shell(tmp_path, late_reads=3).run("org/m")
        assert r.returncode == 0, r.stdout + r.stderr
        assert "OK" in r.stdout

    def test_a_failed_job_is_reported(self, tmp_path):
        r = Shell(tmp_path, outcome="failed").run("org/m")
        assert r.returncode != 0 and "failed" in r.stdout

    def test_a_job_still_retrying_is_reported_as_running_not_failed(self, tmp_path):
        r = Shell(tmp_path, outcome="none").run("org/m")
        assert r.returncode != 0 and "not finished yet" in r.stdout and "failed" not in r.stdout

    @pytest.mark.parametrize("argv", [[], ["--revision"], ["org/m", "--bogus"]])
    def test_bad_usage_is_refused(self, tmp_path, argv):
        r = Shell(tmp_path).run(*argv)
        assert r.returncode != 0 and "usage" in (r.stdout + r.stderr).lower()

    def test_it_is_listed_in_the_help(self):
        head = (ROOT / "platformctl").read_text(encoding="utf-8").split("set -euo pipefail", 1)[0]
        assert "./platformctl cache-model" in head
        assert re.search(r"^\s+cache-model\) cmd_cache_model", (ROOT / "platformctl").read_text(encoding="utf-8"), re.M)


class TestRefusals:
    def test_the_job_fails_at_once_on_a_refusal(self):
        spec = _job(cache_model.render("org/m", "main", "bucket"))["spec"]
        assert spec["backoffLimit"] == 3                    # a failure still resumes
        rule = spec["podFailurePolicy"]["rules"][0]
        assert rule["action"] == "FailJob"
        assert rule["onExitCodes"] == {"containerName": "copy", "operator": "In", "values": [3]}

    def test_the_local_check_explains_a_repo_without_safetensors(self):
        def open_url(url, token):
            assert url == "https://huggingface.co/api/models/org/m-GGUF/revision/main?blobs=true"
            return io.BytesIO(json.dumps({"sha": "a" * 40, "siblings": [{"rfilename": "m.gguf", "size": 1}],
                                          "cardData": {"base_model": "org/m"}}).encode())
        msg = cache_model.check("org/m-GGUF", "main", None, open_url=open_url)
        assert "GGUF" in msg and "cache-model org/m" in msg

    def test_the_local_check_passes_a_servable_repo(self):
        def open_url(url, token):
            return io.BytesIO(json.dumps({"sha": "a" * 40, "siblings": [
                {"rfilename": "model.safetensors", "size": 1}]}).encode())
        assert cache_model.check("org/m", "main", None, open_url=open_url) == ""

    def test_the_local_check_leaves_an_unreachable_or_gated_repo_to_the_job(self):
        def open_url(url, token):
            raise OSError("401 or offline")
        assert cache_model.check("org/m", "main", None, open_url=open_url) == ""

    def test_the_command_stops_before_a_job_when_the_check_refuses(self, tmp_path):
        sh = Shell(tmp_path)
        sh.prelude += ('python3(){ if [ "${2:-}" = check ]; then echo "org/m-GGUF has no .safetensors files" >&2; '
                       'return 3; fi; command python3 "$@"; }\n')
        r = sh.run("org/m-GGUF")
        assert r.returncode != 0 and "DIE" in r.stdout and "no .safetensors" in r.stdout + r.stderr
        assert not sh.applied.exists()

    def test_a_job_refused_by_its_policy_says_a_retry_will_not_help(self, tmp_path):
        r = Shell(tmp_path, outcome="refused").run("org/m")
        assert r.returncode != 0 and "will not help" in r.stdout
