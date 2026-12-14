"""A Deployment with a volume of its own stops its old pod before it starts the new one.

An EBS volume (ReadWriteOnce) attaches to one node. A rolling update starts
the new pod while the old one still runs; when the new pod lands on another
node it waits for a volume the old pod holds, and the old pod is only stopped
once the new one is Ready: the update never ends.

Langfuse's Valkey was such a Deployment (the sub-chart's default strategy).
The E2E upgrade to v2026.12.2 changed its image and stopped there in 3 of 6
jobs (2026-12-09 to 12-11): `langfuse-redis` Pending in PodInitializing, the
`langfuse` app Degraded after 30 minutes. The other 3 passed only when the
new pod landed on the old one's node, or Karpenter replaced that node.

The strategy of the existing Deployment cannot be changed in place. Argo CD
compares with a server-side dry run (ServerSideApply + ServerSideDiff), and
the API server rejects `Recreate` while the object still carries the
`rollingUpdate` defaults it wrote itself, which no field manager owns:
"spec.strategy.rollingUpdate: Forbidden: may not be specified when strategy
`type` is 'Recreate'". The app then stays in ComparisonError and never syncs
(proven with Argo CD v3.6.6 on Kubernetes 1.37, 2026-12-11; sync and compare
annotations and ignoreDifferences do not help). So Valkey has a new name:
Argo CD creates `langfuse-valkey` with Recreate and removes `langfuse-redis`.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LANGFUSE_VALUES = ROOT / "platform/services/langfuse/helm-values.yaml"
# The name the Valkey Deployment had up to v2026.12.1 (the chart's default for
# the `redis` alias). Its strategy can never become Recreate in place.
NAME_UP_TO_V2026_12_1 = "langfuse-redis"


def _manifests():
    for path in sorted((ROOT / "platform").rglob("*.yaml")):
        if path.name == "helm-values.yaml":
            continue
        try:
            docs = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
        except yaml.YAMLError:
            continue    # a template (kro RGD with CEL), not a plain manifest
        for doc in docs:
            if isinstance(doc, dict):
                yield path, doc


def _claims(deployment: dict) -> list[str]:
    volumes = deployment["spec"]["template"]["spec"].get("volumes") or []
    return [v["persistentVolumeClaim"]["claimName"] for v in volumes if "persistentVolumeClaim" in v]


def test_langfuse_valkey_stops_before_it_starts_again():
    redis = yaml.safe_load(LANGFUSE_VALUES.read_text(encoding="utf-8"))["redis"]
    assert redis["dataStorage"]["enabled"] is True
    assert redis["deploymentStrategy"] == "Recreate"


def test_langfuse_valkey_is_a_new_object_for_clusters_that_upgrade():
    redis = yaml.safe_load(LANGFUSE_VALUES.read_text(encoding="utf-8"))["redis"]
    assert redis["fullnameOverride"] == "langfuse-valkey"
    assert redis["fullnameOverride"] != NAME_UP_TO_V2026_12_1


def test_every_deployment_with_a_volume_claim_uses_recreate():
    """The platform's own manifests. A Deployment that a Helm chart renders is
    not read here: it needs a test on the chart's values, as Valkey has above."""
    with_claims = [(path, doc) for path, doc in _manifests() if doc.get("kind") == "Deployment" and _claims(doc)]
    assert with_claims, "expected at least Open WebUI"
    for path, doc in with_claims:
        strategy = (doc["spec"].get("strategy") or {}).get("type")
        assert strategy == "Recreate", f"{path.relative_to(ROOT)}: Deployment {doc['metadata']['name']} mounts " \
                                       f"{_claims(doc)} with strategy {strategy}"
