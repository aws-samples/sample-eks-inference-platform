"""Team workloads cannot call the model servers directly.

The model servers in `inference` need no key: LiteLLM in front of them holds the
keys, the budgets, the rate limits and the per-team model list. A team can start
pods in its own namespace, and from there every model server was reachable, past
all of that. A NetworkPolicy on the namespace now admits every namespace except
the team namespaces (which carry the label `ai-platform/team`), so the platform's
own namespaces and any namespace an operator adds keep working unchanged.

The managed Prometheus scraper of the optional observability stack is not a pod:
it has addresses in the dedicated control-plane subnets, where no pod runs, and
is admitted by those subnets' address ranges. When the control plane shares the
node subnets (`use_intra_subnets = false`) there is no such range to admit
without admitting the pods in it, so none is added.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "terraform/30.eks/30.cluster"
TEAM_LABEL = "ai-platform/team"


def _code(path: Path) -> str:
    return "\n".join(ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("#"))


def _policy() -> str:
    text = _code(STAGE / "inference-network.tf")
    m = re.search(r'resource "kubernetes_network_policy_v1" "inference_ingress" \{\n.*?\n\}(\n|$)', text, flags=re.S)
    assert m, "the ingress policy of the inference namespace was not found"
    return m.group(0)


def test_it_covers_every_pod_of_the_inference_namespace() -> None:
    policy = _policy()
    assert re.search(r'namespace\s*=\s*"inference"', policy)
    assert re.search(r"pod_selector\s*\{\}", policy)
    assert re.search(r'policy_types\s*=\s*\["Ingress"\]', policy), "egress stays open: pods pull weights and images"


def test_every_namespace_but_a_teams_is_admitted() -> None:
    policy = _policy()
    selector = re.search(r"namespace_selector\s*\{(.*?)\n\s{8}\}", policy, flags=re.S)
    assert selector, policy
    assert re.search(rf'key\s*=\s*"{TEAM_LABEL}"', selector.group(1))
    assert re.search(r'operator\s*=\s*"DoesNotExist"', selector.group(1))
    assert "values" not in selector.group(1)


def test_a_team_namespace_carries_the_label_the_policy_excludes() -> None:
    docs = list(yaml.safe_load_all((ROOT / "platform/config/kro/team-onboarding.yaml").read_text(encoding="utf-8")))
    resources = docs[0]["spec"]["resources"]
    namespace = next(r["template"] for r in resources if r["id"] == "teamNamespace")
    assert TEAM_LABEL in namespace["metadata"]["labels"]


def test_the_scraper_is_admitted_by_the_dedicated_control_plane_subnets_only() -> None:
    text = _code(STAGE / "inference-network.tf")
    # No pod has an address in the intra subnets; in the private subnets every pod has.
    assert re.search(r"use_intra_subnets,\s*true\)\s*\?\s*toset\(data\.terraform_remote_state\.vpc\.outputs\.intra_subnet_ids\)"
                     r"\s*:\s*toset\(\[\]\)", text)
    assert "private_subnet" not in text
    policy = _policy()
    assert re.search(r'dynamic "from" \{\s*for_each\s*=\s*data\.aws_subnet\.control_plane_only', policy)
    assert re.search(r"cidr\s*=\s*from\.value\.cidr_block", policy)


def test_it_exists_with_the_namespace() -> None:
    policy = _policy()
    assert re.search(r"count\s*=\s*local\.capabilities\.gitops \? 1 : 0", policy)
    assert "kubernetes_namespace.inference" in policy


def test_the_readme_tells_teams_and_operators() -> None:
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "cannot reach the model servers directly" in text
