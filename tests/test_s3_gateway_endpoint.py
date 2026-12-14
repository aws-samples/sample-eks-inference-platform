"""Every cluster's private subnets reach S3 through a gateway endpoint.

Without one, S3 traffic (the model cache, weights streamed into GPU memory,
ECR image layers) goes through the NAT gateways, billed per GB processed: on a
default (public API) cluster one 626 GB model load cost about $230 in NAT
charges (Stockholm, 2026-12-03). The endpoint was created only for private
clusters, inside the interface-endpoints module.
"""
from __future__ import annotations

import re
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1] / "terraform/10.networking/main.tf"


def _block(text: str, header: str) -> str:
    m = re.search(rf'^{re.escape(header)} \{{\n.*?^\}}\n', text, flags=re.S | re.M)
    assert m, header
    return m.group(0)


def test_the_s3_gateway_endpoint_is_created_for_every_cluster():
    s3 = _block(MAIN.read_text(encoding="utf-8"), 'module "s3_endpoint"')
    assert "count" not in s3, "never conditional"
    assert re.search(r'service\s*=\s*"s3"', s3) and re.search(r'service_type\s*=\s*"Gateway"', s3)
    assert "module.vpc.private_route_table_ids" in s3


def test_a_private_cluster_keeps_its_endpoint():
    text = MAIN.read_text(encoding="utf-8")
    moved = _block(text, "moved")
    assert 'from = module.endpoints[0].aws_vpc_endpoint.this["s3"]' in moved
    assert 'to   = module.s3_endpoint.aws_vpc_endpoint.this["s3"]' in moved
    assert not re.search(r'\n    s3 = \{', _block(text, 'module "endpoints"')), "one S3 endpoint, not two"
