"""The dashboard prices Spot nodes at their Spot price
(dashboard.pricing.SpotPrices, ec2:DescribeSpotPriceHistory). Without the
permission the call is denied and Spot nodes fall back to an estimate, or to
no price at all for a type with no On-Demand price in the region (p5e in
eu-north-1, 2026-12-05)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_dashboard_role_may_read_spot_prices():
    tf = (ROOT / "terraform/30.eks/30.cluster/cluster-dashboard.tf").read_text(encoding="utf-8")
    policy = tf[tf.index('resource "aws_iam_role_policy" "dashboard_pricing"'):]
    policy = policy[:policy.index("\n}\n")]
    assert re.search(r'"ec2:DescribeSpotPriceHistory"', policy)
    code = (ROOT / "platform/services/cluster-dashboard/scripts/dashboard/pricing.py").read_text(encoding="utf-8")
    assert "describe_spot_price_history" in code
