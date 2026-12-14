"""The EKS public API allowlist takes ranges of /16 or narrower.

Refusing only the literal 0.0.0.0/0 left the door open: 0.0.0.0/1 and
128.0.0.0/1 together are the whole internet. The Terraform variable and
`platformctl allow-ip` (which changes the cluster first and the tfvars after)
apply the same floor, so a range one accepts is never refused by the other.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from shell_helpers import function as _function

ROOT = Path(__file__).resolve().parents[1]
VARIABLES = ROOT / "terraform/30.eks/30.cluster/variables.tf"
NAME = "cluster_endpoint_public_access_cidrs"

ACCEPTED = ["203.0.113.10/32", "203.0.113.0/24", "198.51.0.0/16"]
REFUSED = ["0.0.0.0/0", "0.0.0.0/1", "128.0.0.0/1", "10.0.0.0/8", "198.50.0.0/15"]


def _normalize(value: str) -> subprocess.CompletedProcess:
    script = _function("_normalize_cidr") + f'_normalize_cidr "{value}"\n'
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("cidr", ACCEPTED)
def test_allow_ip_accepts_a_scoped_range(cidr):
    r = _normalize(cidr)
    assert r.returncode == 0 and r.stdout.strip() == cidr


def test_allow_ip_reads_a_bare_address_as_a_single_host():
    assert _normalize("203.0.113.10").stdout.strip() == "203.0.113.10/32"


@pytest.mark.parametrize("cidr", REFUSED + ["203.0.113.10/33", "300.0.0.1/32", "example.com"])
def test_allow_ip_refuses_a_broad_or_invalid_range(cidr):
    assert _normalize(cidr).returncode != 0


@pytest.fixture(scope="module")
def variable_only(tmp_path_factory):
    """A Terraform root with only the variable under test (no providers)."""
    if shutil.which("terraform") is None:
        pytest.skip("terraform is not installed")
    block = re.search(rf'^variable "{NAME}" \{{\n.*?^\}}\n', VARIABLES.read_text(encoding="utf-8"), flags=re.S | re.M)
    assert block, f"variable {NAME} not found"
    root = tmp_path_factory.mktemp("cidr-floor")
    (root / "main.tf").write_text(block.group(0), encoding="utf-8")
    init = subprocess.run(["terraform", f"-chdir={root}", "init", "-backend=false", "-input=false"],
                          capture_output=True, text=True, timeout=120)
    if init.returncode != 0:
        pytest.skip("terraform init failed: " + init.stderr.strip()[-200:])
    return root


def _plan(root: Path, cidrs: list[str]) -> subprocess.CompletedProcess:
    value = "[" + ",".join(f'"{c}"' for c in cidrs) + "]"
    env = {**os.environ, f"TF_VAR_{NAME}": value, "TF_IN_AUTOMATION": "1"}
    return subprocess.run(["terraform", f"-chdir={root}", "plan", "-input=false", "-no-color"],
                          capture_output=True, text=True, timeout=120, env=env)


def test_terraform_accepts_scoped_ranges_and_the_empty_default(variable_only):
    assert _plan(variable_only, ACCEPTED).returncode == 0
    assert _plan(variable_only, []).returncode == 0, "private-only clusters leave it empty"


@pytest.mark.parametrize("cidrs", [[c] for c in REFUSED] + [["0.0.0.0/1", "128.0.0.0/1"], ["not-a-cidr"],
                                                           ["203.0.113.10/32", "10.0.0.0/8"]])
def test_terraform_refuses_broad_or_invalid_ranges(variable_only, cidrs):
    r = _plan(variable_only, cidrs)
    assert r.returncode != 0 and "no broader than /16" in r.stderr.replace("\n", " "), r.stderr[-300:]
