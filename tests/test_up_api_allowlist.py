"""`up` refuses to start when this machine's public IP is not in the EKS API
allowlist (cluster_endpoint_public_access_cidrs), instead of building the AWS
side and then timing out on the Kubernetes API about 20 minutes in."""

import os
import subprocess

from shell_helpers import functions as _functions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _check(tmp_path, tfvars, ip="203.0.113.10", env_extra=""):
    vars_dir = tmp_path / "00.global" / "vars"
    vars_dir.mkdir(parents=True)
    (vars_dir / "dev.tfvars").write_text(tfvars)
    public_ip = f'_public_ip(){{ echo "{ip}"; }}\n' if ip else "_public_ip(){ return 1; }\n"
    script = (
        f'set -euo pipefail\nTF_DIR="{tmp_path}"\nREPO_ROOT="{tmp_path}"\n{env_extra}\n'
        'die(){ echo "DIE $*"; exit 1; }\nwarn(){ echo "WARN $*"; }\n'
        + public_ip
        + _functions("_allowlist_verdict", "check_api_allowlist")
        + 'check_api_allowlist dev\necho ok\n'
    )
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)


def test_ip_listed_exactly_passes(tmp_path):
    r = _check(tmp_path, 'cluster_endpoint_public_access_cidrs = ["198.51.100.7/32", "203.0.113.10/32"]\n')
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


def test_ip_inside_a_wider_cidr_passes(tmp_path):
    r = _check(tmp_path, 'cluster_endpoint_public_access_cidrs = ["203.0.113.0/24"]\n')
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


def test_multiline_list_is_read(tmp_path):
    r = _check(tmp_path, 'cluster_endpoint_public_access_cidrs = [\n  "198.51.100.7/32",\n  "203.0.113.10/32", # home\n]\n')
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


def test_ip_not_listed_stops_before_terraform_with_the_fix(tmp_path):
    r = _check(tmp_path, 'cluster_endpoint_public_access_cidrs = ["198.51.100.7/32"]\n')
    assert r.returncode == 1, r.stdout + r.stderr
    assert "DIE" in r.stdout and "203.0.113.10" in r.stdout
    assert "198.51.100.7/32" in r.stdout          # shows what is allowed now
    assert "allow-ip dev --keep" in r.stdout      # the fix for an existing cluster
    assert "203.0.113.10/32" in r.stdout          # the entry to add for a new one


def test_commented_example_line_is_ignored(tmp_path):
    r = _check(tmp_path, '# cluster_endpoint_public_access_cidrs = ["203.0.113.10/32"]\n'
                         'cluster_endpoint_public_access_cidrs = ["198.51.100.7/32"]\n')
    assert r.returncode == 1 and "DIE" in r.stdout, r.stdout + r.stderr


def test_no_list_is_left_to_terraforms_own_check(tmp_path):
    # Terraform's plan-time check refuses an unscoped public endpoint with its own message.
    r = _check(tmp_path, '# cluster_endpoint_public_access_cidrs = ["<REPLACE>/32"]\n')
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


def test_private_cluster_skips_the_check(tmp_path):
    r = _check(tmp_path, 'cluster_config = {\n  private_eks_cluster = true\n}\n'
                         'cluster_endpoint_public_access_cidrs = ["198.51.100.7/32"]\n')
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


def test_undetectable_ip_warns_and_continues(tmp_path):
    r = _check(tmp_path, 'cluster_endpoint_public_access_cidrs = ["198.51.100.7/32"]\n', ip="")
    assert r.returncode == 0 and "WARN" in r.stdout and "ok" in r.stdout, r.stdout + r.stderr


def test_operator_can_skip_the_check(tmp_path):
    # e.g. the API is reached through a proxy whose egress IP differs from checkip's answer
    r = _check(tmp_path, 'cluster_endpoint_public_access_cidrs = ["198.51.100.7/32"]\n',
               env_extra="export PLATFORM_SKIP_IP_CHECK=1")
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


def test_up_checks_the_allowlist_before_provisioning():
    body = _functions("cmd_up")
    assert body.index('check_api_allowlist "$env"') < body.index("make -C")
