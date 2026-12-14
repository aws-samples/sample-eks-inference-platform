"""The S3 model cache answers TLS requests only.

A bucket policy denies every request made without TLS (aws:SecureTransport
false), to the bucket and to its objects. Every client of the cache already
uses HTTPS (s5cmd, the Run:ai streamer, the cache-model Job, the AWS CLI and
Terraform), and the S3 gateway endpoint carries HTTPS like any other path, so
nothing that works today is refused.

The policy is the only one on the bucket (a second aws_s3_bucket_policy would
overwrite it), its ARNs come from the bucket resource (the partition is right
in aws and aws-eusc), and `platformctl down` keeps it with a kept bucket.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLUSTER = ROOT / "terraform" / "30.eks" / "30.cluster"
CAP = CLUSTER / "capabilities.tf"


def _resource(text: str, kind: str, name: str) -> str:
    start = text.index(f'resource "{kind}" "{name}" {{')
    depth, i = 0, text.index("{", start)
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[start:j + 1]
    raise AssertionError(f"unbalanced braces in {kind}.{name}")


def policy() -> str:
    return _resource(CAP.read_text(encoding="utf-8"), "aws_s3_bucket_policy", "model_cache")


def test_one_policy_for_the_bucket():
    found = [f.name for f in CLUSTER.glob("*.tf")
             for _ in re.finditer(r'resource "aws_s3_bucket_policy"', f.read_text(encoding="utf-8"))]
    assert found == ["capabilities.tf"], found
    body = policy()
    assert "count  = local.capabilities.gitops ? 1 : 0" in body
    assert re.search(r"bucket\s*=\s*aws_s3_bucket\.model_cache\[0\]\.id", body)


def test_it_denies_requests_without_tls_to_the_bucket_and_its_objects():
    body = policy()
    assert re.search(r'Effect\s*=\s*"Deny"', body)
    assert re.search(r'Principal\s*=\s*"\*"', body)
    assert re.search(r'Action\s*=\s*"s3:\*"', body)
    assert re.search(r'"aws:SecureTransport"\s*=\s*"false"', body)
    assert re.search(r"Bool\s*=", body)
    res = re.search(r"Resource\s*=\s*\[\s*\n(.*?)\n\s*\]", body, flags=re.S).group(1)
    items = [line.strip().rstrip(",") for line in res.splitlines() if line.strip()]
    assert sorted(items) == sorted(["aws_s3_bucket.model_cache[0].arn",
                                    '"${aws_s3_bucket.model_cache[0].arn}/*"'])


def test_it_allows_nothing():
    """Access stays with the IAM roles; a Deny-only policy is not public
    (block_public_policy stays on)."""
    assert not re.search(r'Effect\s*=\s*"Allow"', policy())


def test_no_hand_built_arn():
    assert "arn:aws:" not in policy() and "local.model_cache_bucket" not in policy()


def test_a_kept_bucket_keeps_its_policy():
    text = (ROOT / "platformctl").read_text(encoding="utf-8")
    block = re.search(r"^MODEL_CACHE_TF_ADDRS=\(\n(.*?)^\)", text, flags=re.S | re.M).group(1)
    assert "'aws_s3_bucket_policy.model_cache[0]'" in block
