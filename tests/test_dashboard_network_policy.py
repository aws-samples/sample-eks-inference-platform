"""The dashboard's read APIs have no native auth, so only oauth2-proxy may
reach the backend port. The ingress and ./platformctl tunnel both go through
the proxy; a direct pod caller must not bypass it."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "platform/services/cluster-dashboard"


def _docs(name):
    return [d for d in yaml.safe_load_all((APP / name).read_text()) if d]


def test_only_oauth2_proxy_may_reach_the_dashboard_backend():
    policies = [d for d in _docs("manifests.yaml") if d.get("kind") == "NetworkPolicy"
                and (d.get("spec", {}).get("podSelector", {}).get("matchLabels") or {}) == {"app": "cluster-dashboard"}]
    assert len(policies) == 1, "one policy for the backend; another could widen it"
    spec = policies[0]["spec"]
    assert spec["policyTypes"] == ["Ingress"]
    assert spec["ingress"] == [{
        "from": [{"podSelector": {"matchLabels": {"app": "oauth2-proxy"}}}],
        "ports": [{"protocol": "TCP", "port": 8080}],
    }], "no allow-all rule and no second source"


def test_the_proxy_has_the_label_the_policy_selects():
    proxy = next(d for d in _docs("oauth2-proxy.yaml") if d.get("kind") == "Deployment")
    assert proxy["spec"]["template"]["metadata"]["labels"]["app"] == "oauth2-proxy"