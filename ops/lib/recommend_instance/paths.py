"""Single source of truth for the GitOps workloads directory layout.

Shared by render.py (where `--deploy` WRITES a model manifest) and gitops.py
(where `--undeploy` FINDS and deletes it). Keeping the directory map in one
place prevents the deploy/undeploy drift that made `--undeploy` fail for
vLLM-tier models: deploy wrote them under workloads/models/inference/ while
undeploy only searched the top level of workloads/models/.
"""

from __future__ import annotations

import os
import re

# Repo-relative roots.
WORKLOADS_ROOT = "workloads"
MODELS_ROOT = "workloads/models"             # VLLMEndpoint tree: inference/
SCALE_MODELS_DIR = "workloads/scale-models"  # LLMDEndpoint / LLMDDisaggEndpoint (flat)

# Where `--deploy` writes each kind's manifest. VLLMEndpoints default to the
# platform-shared `inference` namespace directory; the llm-d tiers live flat in
# scale-models. Argo CD syncs workloads/models/inference/ only; `--undeploy`
# still searches the whole models tree, so a file placed elsewhere by hand can
# be removed with it.
KIND_DIR = {
    "VLLMEndpoint": f"{MODELS_ROOT}/inference",
    "MultiNodeEndpoint": f"{MODELS_ROOT}/inference",
    "LLMDEndpoint": SCALE_MODELS_DIR,
    "LLMDDisaggEndpoint": SCALE_MODELS_DIR,
    # Bedrock models (no GPU/infra) live alongside the vLLM models; the recursive
    # find_model_files() search below makes `--undeploy <name>` work for them too.
    "BedrockModel": f"{MODELS_ROOT}/inference",
}

# A model name doubles as a Kubernetes object name, so it must be an RFC 1123
# label. Validating it before it touches a filesystem path ALSO blocks path
# traversal in `--undeploy NAME` (no '/', no '..', no absolute paths).
# NOTE: anchor with \A...\Z, not ^...$ — Python's $ also matches just BEFORE a
# trailing "\n", which would let a value like "name\n" slip through and inject a
# line into the emitted YAML manifest. \Z matches only the true end of string.
_MODEL_NAME = re.compile(r"\A[a-z0-9]([a-z0-9-]*[a-z0-9])?\Z")

# A Hugging Face model id: `org/name` (or a bare canonical `name`). The charset
# is letters/digits plus . _ - and a single slash — deliberately NO quotes,
# spaces, or newlines, so a validated id is safe to interpolate into a YAML
# manifest that gets committed and applied by ArgoCD (blocks YAML injection).
_HF_MODEL_ID = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?\Z")

# An EC2 instance type: `<family>.<size>` (e.g. g6.2xlarge, g4dn.xlarge,
# p3dn.24xlarge). Family is a lowercase letter followed by letters/digits with
# an optional hyphen suffix; size is letters/digits. Deliberately NO quotes,
# spaces, or newlines, so a validated value is safe to interpolate into the YAML
# manifest that `--deploy` commits and ArgoCD applies (blocks YAML injection).
# Anchored with \A...\Z (not $, which also matches before a trailing newline).
_INSTANCE_TYPE = re.compile(r"\A[a-z][a-z0-9]*(-[a-z0-9]+)?\.[a-z0-9]+\Z")
# A container image reference: [registry[:port]/]path[:tag][@sha256:digest].
# Lowercase path components joined by single separators, as the OCI
# distribution spec allows; nothing that could break or extend YAML.
_IMAGE_COMPONENT = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
_IMAGE_REF = re.compile(
    rf"\A{_IMAGE_COMPONENT}(?::[0-9]{{1,5}})?(?:/{_IMAGE_COMPONENT})*"
    r"(?::[A-Za-z0-9_][A-Za-z0-9._-]{0,127})?(?:@sha256:[a-f0-9]{64})?\Z")


def is_valid_model_name(name: str) -> bool:
    """True if `name` is a safe RFC 1123 label (and therefore path-traversal-safe)."""
    return bool(name) and len(name) <= 63 and _MODEL_NAME.match(name) is not None


def is_valid_hf_model_id(model_id: str) -> bool:
    """True if `model_id` is a well-formed Hugging Face id safe to embed in YAML."""
    return bool(model_id) and len(model_id) <= 200 and _HF_MODEL_ID.match(model_id) is not None


def is_valid_instance_type(instance_type: str) -> bool:
    """True if `instance_type` is a well-formed EC2 instance type safe to embed in YAML."""
    return bool(instance_type) and len(instance_type) <= 40 and _INSTANCE_TYPE.match(instance_type) is not None


def is_valid_image_ref(ref: str) -> bool:
    """True if `ref` is a well-formed container image reference safe to embed in YAML."""
    return bool(ref) and len(ref) <= 255 and _IMAGE_REF.match(ref) is not None


def find_model_files(root: str, name: str) -> list[str]:
    """Repo-relative paths of every ``<name>.yaml`` under the models tree and the
    scale-models dir.

    Recursive under MODELS_ROOT so it finds the ``inference/`` placement and a
    file placed in another subdirectory by hand; flat for scale-models. Caller MUST validate `name` with is_valid_model_name first.
    """
    matches: list[str] = []
    flat = os.path.join(SCALE_MODELS_DIR, f"{name}.yaml")
    if os.path.isfile(os.path.join(root, flat)):
        matches.append(flat)
    models_abs = os.path.join(root, MODELS_ROOT)
    if os.path.isdir(models_abs):
        for dirpath, _dirs, files in os.walk(models_abs):
            if f"{name}.yaml" in files:
                matches.append(os.path.relpath(os.path.join(dirpath, f"{name}.yaml"), root))
    return sorted(matches)


def list_deployed_models(root: str) -> list[tuple[str, str]]:
    """``(name, repo-relative-path)`` for every deployed model manifest across the
    models tree and scale-models dir, excluding ``*.example`` templates."""
    out: list[tuple[str, str]] = []
    for base in (MODELS_ROOT, SCALE_MODELS_DIR):
        base_abs = os.path.join(root, base)
        if not os.path.isdir(base_abs):
            continue
        for dirpath, _dirs, files in os.walk(base_abs):
            for f in files:
                if f.endswith(".yaml") and not f.endswith(".example"):
                    rel = os.path.relpath(os.path.join(dirpath, f), root)
                    out.append((f[:-5], rel))
    return sorted(out)
