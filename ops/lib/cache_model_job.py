#!/usr/bin/env python3
"""Copy a Hugging Face model into the streaming layout of the S3 model cache.

Runs as the Job that `platformctl cache-model` starts in the cluster, under the
model-cache-writer service account (write access to weights/* of the cache
bucket and nothing else). Standalone: the standard library plus boto3.

  s3://<bucket>/weights/<org>/<model>/<file>     the repo's files, as they are
  s3://<bucket>/weights/.complete/<org>/<model>.json   written last: the copy is complete

Every file is streamed from Hugging Face into an S3 multipart upload (no local
disk) and checked against the hash Hugging Face publishes for it (SHA-256 for
LFS files, the git blob SHA-1 for the others), which is also stored as the
object's metadata. An object whose size and recorded hash match is kept, so a
rerun resumes. The marker is removed before anything changes and written only
after every file is verified: a model is streamed only when it exists.

Environment: MODEL_ID, REVISION (default main), BUCKET, HF_TOKEN (optional),
CONCURRENCY (files in flight, default 4).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

HF = "https://huggingface.co"
WEIGHTS_ROOT = "weights"
HASH_METADATA = "hf-hash"
# Weight formats vLLM does not read when safetensors are present.
OTHER_WEIGHTS = (".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".h5", ".msgpack", ".ot", ".tflite", ".pkl")
SKIP_DIRS = ("original/",)
SKIP_FILES = {".gitattributes"}
_MODEL_ID = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_PATH_SEGMENT = re.compile(r"\A[A-Za-z0-9_.][A-Za-z0-9._ +@=-]*\Z")   # "." and ".." refused below
CHUNK = 8 * 1024 * 1024


# A refusal no retry can change (the Job's podFailurePolicy fails it at once).
EXIT_REFUSED = 3
# What other weight formats are, for the message that refuses them.
_FORMAT_NAMES = (
    (".gguf", "GGUF, llama.cpp's format"),
    ((".bin", ".pt", ".pth", ".ckpt", ".pkl"), "PyTorch pickles"),
    (".onnx", "ONNX"),
    ((".h5", ".msgpack", ".tflite"), "TensorFlow/Flax files"),
)


class CacheError(Exception):
    pass


class RepoNotServable(CacheError):
    """The repo cannot be cached for streaming at all: retrying will not help."""


def _log(msg: str) -> None:
    print(msg, flush=True)


def _safe_path(path: str) -> bool:
    return bool(path) and all(_PATH_SEGMENT.match(seg) and seg not in (".", "..") for seg in path.split("/"))


def _base_models(card: dict | None) -> list[str]:
    base = (card or {}).get("base_model")
    found = [base] if isinstance(base, str) else list(base) if isinstance(base, list) else []
    return [b for b in found if isinstance(b, str) and _MODEL_ID.match(b)]


def no_safetensors_message(names: list[str], card: dict | None = None) -> str:
    """Why a repo without safetensors cannot be cached, and what to cache instead."""
    formats = [label for ext, label in _FORMAT_NAMES if any(n.endswith(ext) for n in names)]
    held = f" (it holds {' and '.join(formats)})" if formats else ""
    lines = [f"the repo has no .safetensors files{held}. The model cache streams safetensors into vLLM, "
             "which on this platform serves safetensors checkpoints."]
    bases = _base_models(card)
    if bases:
        lines.append(f"Cache the model it was made from instead: ./platformctl cache-model {bases[0]}")
    else:
        lines.append("Cache a repository of the same model that publishes .safetensors files "
                     "(usually the original one, not a -GGUF or other converted copy).")
    return " ".join(lines)


def select_files(siblings: list[dict], card: dict | None = None) -> list[str]:
    """The repo files to copy: everything vLLM reads, without other weight formats."""
    names = [str(s.get("rfilename", "")) for s in siblings]
    for name in names:
        if not _safe_path(name):
            raise RepoNotServable(f"refusing a repo file whose path leaves the model directory: {name!r}")
    if not any(n.endswith(".safetensors") for n in names):
        raise RepoNotServable(no_safetensors_message(names, card))
    return sorted(n for n in names
                  if n not in SKIP_FILES and not n.startswith(SKIP_DIRS) and not n.endswith(OTHER_WEIGHTS))


def expected_hash(sibling: dict) -> str:
    lfs = sibling.get("lfs") or {}
    if lfs.get("sha256"):
        return "sha256:" + lfs["sha256"]
    if sibling.get("blobId"):
        return "gitsha1:" + sibling["blobId"]
    return ""


class _Hashing:
    """A reader that hashes what passes through it."""

    def __init__(self, stream, size: int):
        self._stream, self.count = stream, 0
        self._sha256 = hashlib.sha256()
        self._sha1 = hashlib.sha1(b"blob %d\0" % size)

    def read(self, n: int = -1) -> bytes:
        data = self._stream.read(CHUNK if n is None or n < 0 else n)
        self.count += len(data)
        self._sha256.update(data)
        self._sha1.update(data)
        return data

    def digest(self, kind: str) -> str:
        return {"sha256": self._sha256.hexdigest(), "gitsha1": self._sha1.hexdigest()}[kind]


def _key(model: str, path: str) -> str:
    return f"{WEIGHTS_ROOT}/{model}/{path}"


def _marker(model: str) -> str:
    return f"{WEIGHTS_ROOT}/.complete/{model}.json"


def _copy_one(model: str, sha: str, sibling: dict, token: str | None, open_url: Callable, s3) -> None:
    path, size, want = sibling["rfilename"], int(sibling.get("size") or 0), expected_hash(sibling)
    url = f"{HF}/{model}/resolve/{sha}/{urllib.parse.quote(path)}"
    stream = open_url(url, token)
    try:
        reader = _Hashing(stream, size)
        s3.upload(reader, _key(model, path), {HASH_METADATA: want} if want else {})
    finally:
        getattr(stream, "close", lambda: None)()
    got = f"{want.split(':', 1)[0]}:{reader.digest(want.split(':', 1)[0])}" if want else ""
    if reader.count != size or got != want:
        s3.delete(_key(model, path))
        raise CacheError(f"{path}: the copy does not match what Hugging Face publishes "
                         f"({reader.count} of {size} bytes, hash {got or 'none'} vs {want or 'none'})")
    _log(f"copied {path} ({size:,} bytes)")


def cache_model(model: str, revision: str, token: str | None, *, open_url: Callable, s3,
                concurrency: int = 4) -> dict:
    """Copy `model` at `revision` into the cache. Returns a summary."""
    if not _MODEL_ID.match(model):
        raise RepoNotServable(f"not a Hugging Face model id: {model!r}")
    info_url = f"{HF}/api/models/{model}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"
    info = json.load(open_url(info_url, token))
    sha = str(info.get("sha") or "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise CacheError(f"Hugging Face did not resolve {model}@{revision} to a commit")
    siblings = {s["rfilename"]: s for s in info.get("siblings") or []}
    files = select_files(list(siblings.values()), info.get("cardData"))

    def current(path: str) -> bool:
        head = s3.head(_key(model, path))
        want = expected_hash(siblings[path])
        return bool(head and want and head["size"] == int(siblings[path].get("size") or 0)
                    and head["metadata"].get(HASH_METADATA) == want)

    todo = [p for p in files if not current(p)]
    kept = len(files) - len(todo)
    marker_there = s3.head(_marker(model)) is not None
    if not todo and marker_there:
        _log(f"{model}@{sha}: the cache is complete; nothing to do")
        return {"revision": sha, "copied": 0, "kept": kept, "bytes": 0}
    if todo and marker_there:
        s3.delete(_marker(model))          # not complete until every file is verified again

    _log(f"{model}@{sha}: copying {len(todo)} file(s), keeping {kept}")
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(_copy_one, model, sha, siblings[p], token, open_url, s3) for p in todo]
        for f in futures:
            try:
                f.result()
            except Exception as e:  # noqa: BLE001 — every file is reported, then the run fails
                errors.append(str(e))
    if errors:
        raise CacheError("; ".join(errors))

    total = sum(int(siblings[p].get("size") or 0) for p in files)
    s3.put_json(_marker(model), {
        "model": model, "revision": sha, "files": files, "bytes": total,
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    })
    _log(f"{model}@{sha}: complete ({total:,} bytes in {len(files)} files)")
    return {"revision": sha, "copied": len(todo), "kept": kept, "bytes": total}


def open_url(url: str, token: str | None):
    """GET `url`. The token is sent to huggingface.co only, and never along a
    redirect (downloads redirect to pre-signed storage URLs)."""
    req = urllib.request.Request(url, headers={"User-Agent": "ai-platform-cache-model/1"})
    if token and urllib.parse.urlsplit(url).hostname == "huggingface.co":
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(req, timeout=120)  # noqa: S310 — https URLs built above


class BotoS3:
    """The S3 operations the copy needs, on one bucket."""

    def __init__(self, bucket: str):
        import boto3
        from boto3.s3.transfer import TransferConfig
        self._s3, self._bucket = boto3.client("s3"), bucket
        self._transfer = TransferConfig(multipart_chunksize=64 * 1024 * 1024, max_concurrency=4)

    def head(self, key: str) -> dict | None:
        try:
            r = self._s3.head_object(Bucket=self._bucket, Key=key)
        except Exception as e:  # noqa: BLE001
            if str(((getattr(e, "response", None) or {}).get("Error") or {}).get("Code")) in ("404", "NotFound", "NoSuchKey"):
                return None
            raise
        return {"size": int(r["ContentLength"]), "metadata": dict(r.get("Metadata") or {})}

    def upload(self, reader, key: str, metadata: dict) -> None:
        self._s3.upload_fileobj(reader, self._bucket, key, ExtraArgs={"Metadata": metadata}, Config=self._transfer)

    def put_json(self, key: str, doc: dict) -> None:
        self._s3.put_object(Bucket=self._bucket, Key=key, Body=json.dumps(doc, indent=2).encode(),
                            ContentType="application/json")

    def delete(self, key: str) -> None:
        self._s3.delete_object(Bucket=self._bucket, Key=key)


def main() -> int:
    model, bucket = os.environ.get("MODEL_ID", ""), os.environ.get("BUCKET", "")
    if not model or not bucket:
        _log("error: MODEL_ID and BUCKET are required")
        return 2
    try:
        summary = cache_model(model, os.environ.get("REVISION", "main") or "main",
                              os.environ.get("HF_TOKEN") or None, open_url=open_url, s3=BotoS3(bucket),
                              concurrency=int(os.environ.get("CONCURRENCY", "4")))
    except RepoNotServable as e:
        _log(f"error: {e}")
        return EXIT_REFUSED
    except CacheError as e:
        _log(f"error: {e}")
        return 1
    _log(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
