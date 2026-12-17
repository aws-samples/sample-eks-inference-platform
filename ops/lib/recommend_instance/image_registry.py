"""image_registry.py: which build an image tag points to, read from its registry.

new-model pins a recipe's image to the digest it resolved and checks the
recipe's options against that build (image_check.py). Only the manifest and
the image's config are read (a few KB), never its layers: the build's digest
and its CUDA_VERSION. Works with Docker Hub and any registry that speaks the
OCI distribution API with anonymous bearer tokens (ghcr.io, public.ecr.aws,
nvcr.io).
"""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .model import _SSL_CONTEXT   # the CA bundle that works for Hugging Face here

TIMEOUT_S = 10
MAX_BYTES = 4 * 1024 * 1024
ARCHITECTURE = "amd64"          # the GPU nodes' architecture (x86_64 GPU instances)
_ACCEPT = ", ".join((
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
))
_DOCKER_HUB = "registry-1.docker.io"
_CHALLENGE = re.compile(r'(\w+)="([^"]*)"')


@dataclass(frozen=True)
class ImageInfo:
    digest: str           # sha256:..., the tag's manifest (or index) digest
    cuda_version: str     # the image's CUDA_VERSION ("" when it sets none)


_CACHE: dict[str, ImageInfo | None] = {}


def clear_cache() -> None:
    _CACHE.clear()


def split_ref(ref: str) -> tuple[str, str, str]:
    """(registry host, repository, tag or digest) of an image reference."""
    name, _, digest = ref.partition("@")
    first, _, rest = name.partition("/")
    if rest and ("." in first or ":" in first or first == "localhost"):
        host, path = first, rest
    else:
        host, path = _DOCKER_HUB, name
    if host in ("docker.io", "index.docker.io"):
        host = _DOCKER_HUB
    repo, _, tag = path.rpartition(":") if ":" in path.rsplit("/", 1)[-1] else (path, "", "latest")
    if host == _DOCKER_HUB and "/" not in repo:
        repo = f"library/{repo}"
    return host, repo, digest or tag


class _NoTokenToAnotherHost(urllib.request.HTTPRedirectHandler):
    """A blob redirects to an object store with a signed URL: the registry's
    token is not sent there (some stores refuse a request with both)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_OPENER = urllib.request.build_opener(urllib.request.HTTPSHandler(context=_SSL_CONTEXT), _NoTokenToAnotherHost)


def _http(url: str, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "ai-platform-new-model", **headers})
    try:
        with _OPENER.open(req, timeout=TIMEOUT_S) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read(MAX_BYTES)
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, b""


class _Session:
    """One repository's reads, with the bearer token its registry hands out."""

    def __init__(self, host: str, repo: str):
        self.base, self.repo, self.token = f"https://{host}/v2/{repo}", repo, ""

    def get(self, path: str, accept: str = _ACCEPT) -> tuple[dict[str, str], bytes] | None:
        for _ in range(2):
            headers = {"Accept": accept, **({"Authorization": f"Bearer {self.token}"} if self.token else {})}
            status, resp_headers, body = _http(f"{self.base}/{path}", headers)
            if status == 401 and not self.token and self._authenticate(resp_headers.get("www-authenticate", "")):
                continue
            return (resp_headers, body) if status == 200 else None
        return None

    def _authenticate(self, challenge: str) -> bool:
        params = dict(_CHALLENGE.findall(challenge))
        realm = params.pop("realm", "")
        if not challenge.lower().startswith("bearer") or not realm.startswith("https://"):
            return False
        if not params.get("scope", "").startswith("repository:"):     # public.ecr.aws says scope="aws"
            params["scope"] = f"repository:{self.repo}:pull"
        status, _, body = _http(f"{realm}?{urllib.parse.urlencode(params)}", {})
        try:
            doc = json.loads(body) if status == 200 else {}
        except ValueError:
            return False
        self.token = str(doc.get("token") or doc.get("access_token") or "")
        return bool(self.token)


def _json(found: tuple[dict[str, str], bytes] | None) -> dict:
    try:
        doc = json.loads(found[1]) if found else {}
    except ValueError:
        return {}
    return doc if isinstance(doc, dict) else {}


def _cuda_version(session: _Session, manifest: dict) -> str:
    """CUDA_VERSION from the image's config, for the nodes' architecture."""
    for m in manifest.get("manifests") or ():
        if (m.get("platform") or {}).get("architecture") == ARCHITECTURE:
            manifest = _json(session.get(f"manifests/{m['digest']}"))
            break
    config_digest = (manifest.get("config") or {}).get("digest")
    config = _json(session.get(f"blobs/{config_digest}", accept="*/*")) if config_digest else {}
    for env in (config.get("config") or {}).get("Env") or ():
        if isinstance(env, str) and env.startswith("CUDA_VERSION="):
            return env.split("=", 1)[1]
    return ""


def _resolve(ref: str) -> ImageInfo | None:
    host, repo, reference = split_ref(ref)
    session = _Session(host, repo)
    found = session.get(f"manifests/{reference}")
    if found is None:
        return None
    # A manifest's digest is the sha256 of its bytes (public.ecr.aws sends no header).
    digest = (reference if reference.startswith("sha256:")
              else found[0].get("docker-content-digest") or f"sha256:{hashlib.sha256(found[1]).hexdigest()}")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return None
    return ImageInfo(digest, _cuda_version(session, _json(found)))


def resolve(ref: str) -> ImageInfo | None:
    """The build `ref` points to now; None when its registry cannot be read."""
    if ref not in _CACHE:
        try:
            _CACHE[ref] = _resolve(ref)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError,
                KeyError, TypeError, AttributeError):
            _CACHE[ref] = None
    return _CACHE[ref]
