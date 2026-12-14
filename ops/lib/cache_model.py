#!/usr/bin/env python3
"""Render the Kubernetes objects `platformctl cache-model` applies.

  cache_model.py render <hf-model-id> --revision REV --bucket BUCKET
  cache_model.py check  <hf-model-id> --revision REV

`render` prints a JSON `List` with the ConfigMap that carries the copy script
(cache_model_job.py, next to this file) and the Job that runs it. JSON, so no
value given on the command line can change the structure of the manifest; the
values are validated as well.

`check` asks Hugging Face, from the operator's machine, whether the repo can be
cached at all (it has safetensors), so a repo that cannot is refused before a
Job starts, with what to cache instead. Exit 3 and the reason on stderr when it
cannot; 0 otherwise, also when Hugging Face cannot be asked (gated without a
token, offline): the Job, which has the cluster's token, decides then.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import cache_model_job

NAMESPACE = "inference"
SERVICE_ACCOUNT = "model-cache-writer"
SCRIPT_CONFIGMAP = "cache-model-script"
SCRIPT = Path(__file__).with_name("cache_model_job.py")
IMAGE = "python:3.15-slim"
BOTO3 = "boto3==1.44.23"
_MODEL_ID = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_REVISION = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,99}\Z")
_BUCKET = re.compile(r"\A[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]\Z")
LOCKED_DOWN = {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}


def job_name(model_id: str, revision: str) -> str:
    """cache-<model>-<8 hex of model@revision>, a valid Kubernetes name."""
    slug = re.sub(r"[^a-z0-9]+", "-", model_id.split("/")[-1].lower()).strip("-")[:40].strip("-") or "model"
    digest = hashlib.sha256(f"{model_id}@{revision}".encode()).hexdigest()[:8]
    return f"cache-{slug}-{digest}"


def render(model_id: str, revision: str, bucket: str) -> dict:
    if not _MODEL_ID.match(model_id or ""):
        raise ValueError(f"not a Hugging Face model id (org/name): {model_id!r}")
    if not _REVISION.match(revision or ""):
        raise ValueError(f"not a revision (a branch, tag or commit): {revision!r}")
    if not _BUCKET.match(bucket or ""):
        raise ValueError(f"not an S3 bucket name: {bucket!r}")
    name = job_name(model_id, revision)
    labels = {"app.kubernetes.io/part-of": "ai-platform", "app.kubernetes.io/name": "cache-model"}
    configmap = {
        "apiVersion": "v1", "kind": "ConfigMap",
        "metadata": {"name": SCRIPT_CONFIGMAP, "namespace": NAMESPACE,
                     "labels": {"app.kubernetes.io/part-of": "ai-platform"}},
        "data": {SCRIPT.name: SCRIPT.read_text(encoding="utf-8")},
    }
    env = [
        {"name": "MODEL_ID", "value": model_id},
        {"name": "REVISION", "value": revision},
        {"name": "BUCKET", "value": bucket},
        {"name": "CONCURRENCY", "value": "4"},
        {"name": "PYTHONPATH", "value": "/pydeps"},
        {"name": "PYTHONUNBUFFERED", "value": "1"},
        {"name": "HOME", "value": "/tmp"},
        {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf-token", "key": "token", "optional": True}}},
    ]
    job = {
        "apiVersion": "batch/v1", "kind": "Job",
        "metadata": {"name": name, "namespace": NAMESPACE, "labels": labels},
        "spec": {
            # Each attempt keeps what an earlier one copied and verified.
            "backoffLimit": 3,
            # A refusal (exit 3: no safetensors, an unsafe path) is final:
            # retrying cannot change the repo.
            "podFailurePolicy": {"rules": [{
                "action": "FailJob",
                "onExitCodes": {"containerName": "copy", "operator": "In",
                                "values": [cache_model_job.EXIT_REFUSED]},
            }]},
            "activeDeadlineSeconds": 12 * 3600,
            "ttlSecondsAfterFinished": 24 * 3600,
            "template": {
                "metadata": {"labels": labels},
                "spec": {
                    "serviceAccountName": SERVICE_ACCOUNT,
                    "restartPolicy": "Never",
                    "nodeSelector": {"kubernetes.io/arch": "amd64"},
                    "securityContext": {"runAsNonRoot": True, "runAsUser": 65532,
                                        "seccompProfile": {"type": "RuntimeDefault"}},
                    "initContainers": [{
                        "name": "install-pydeps", "image": IMAGE,
                        "command": ["/bin/sh", "-c"],
                        "args": [f"pip install --no-cache-dir --target=/pydeps {BOTO3}"],
                        "env": [{"name": "HOME", "value": "/tmp"}],
                        "volumeMounts": [{"name": "pydeps", "mountPath": "/pydeps"},
                                         {"name": "tmp", "mountPath": "/tmp"}],
                        "securityContext": LOCKED_DOWN,
                        "resources": {"requests": {"cpu": "100m", "memory": "256Mi"}, "limits": {"memory": "512Mi"}},
                    }],
                    "containers": [{
                        "name": "copy", "image": IMAGE,
                        "command": ["python3", f"/scripts/{SCRIPT.name}"],
                        "env": env,
                        "volumeMounts": [{"name": "script", "mountPath": "/scripts", "readOnly": True},
                                         {"name": "pydeps", "mountPath": "/pydeps", "readOnly": True},
                                         {"name": "tmp", "mountPath": "/tmp"}],
                        "securityContext": LOCKED_DOWN,
                        # Streams through memory: 4 files x 4 parts x 64 MiB in flight.
                        "resources": {"requests": {"cpu": "1", "memory": "2Gi"}, "limits": {"memory": "4Gi"}},
                    }],
                    "volumes": [{"name": "script", "configMap": {"name": SCRIPT_CONFIGMAP}},
                                {"name": "pydeps", "emptyDir": {}},
                                {"name": "tmp", "emptyDir": {"sizeLimit": "1Gi"}}],
                },
            },
        },
    }
    return {"apiVersion": "v1", "kind": "List", "items": [configmap, job]}


def _hf() -> str:
    return os.environ.get("HF_ENDPOINT", cache_model_job.HF).rstrip("/")


def _open_hf(url: str, token: str | None):
    from recommend_instance.model import _SSL_CONTEXT   # the CA bundle that works for Hugging Face here
    req = urllib.request.Request(url, headers={"User-Agent": "ai-platform-cache-model/1"})
    if token and urllib.parse.urlsplit(url).hostname == "huggingface.co":
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(req, timeout=20, context=_SSL_CONTEXT)  # noqa: S310 - https URL built here


def check(model_id: str, revision: str, token: str | None, *, open_url=_open_hf) -> str:
    """Why `model_id` cannot be cached ("" when it can, or when Hugging Face
    cannot be asked from here)."""
    url = f"{_hf()}/api/models/{model_id}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"
    try:
        info = json.load(open_url(url, token))
        cache_model_job.select_files(list(info.get("siblings") or []), info.get("cardData"))
    except cache_model_job.RepoNotServable as e:
        return f"{model_id}: {e}"
    except (OSError, ValueError, AttributeError, TypeError):
        return ""
    return ""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cache_model.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("model")
    r.add_argument("--revision", default="main")
    r.add_argument("--bucket", required=True)
    c = sub.add_parser("check")
    c.add_argument("model")
    c.add_argument("--revision", default="main")
    a = p.parse_args(argv)
    if a.cmd == "check":
        if not _MODEL_ID.match(a.model or "") or not _REVISION.match(a.revision or ""):
            return 0                               # render refuses it with the reason
        reason = check(a.model, a.revision, os.environ.get("HF_TOKEN") or None)
        if reason:
            print(f"error: {reason}", file=sys.stderr)
            return cache_model_job.EXIT_REFUSED
        return 0
    try:
        print(json.dumps(render(a.model, a.revision, a.bucket), indent=2))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
