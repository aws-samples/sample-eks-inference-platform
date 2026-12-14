"""Investigator and Remediator Job specs. These Jobs run with cluster read
(investigator) or scoped write (remediator) access, so their exact shape
(service account, security context, deadlines, mounts, env) is pinned here."""
import json

from dash_testlib import check_golden
from pha import jobs

INV = "1234abcd-0000-0000-0000-000000000000"
PAYLOAD = {"trigger_kind": "CrashLoopBackOff", "kind": "Deployment",
           "namespace": "inference", "name": "qwen"}


def without_pins(job, packages):
    """The Job with its pip pins replaced by a placeholder. The pins move with
    automated dependency updates, which change only the module constant; the
    golden file pins the Job's shape. The pins must stay exact (`==`) and
    must be the ones the Job installs."""
    assert packages.split() and all("==" in p for p in packages.split()), packages
    text = json.dumps(job)
    assert packages in text, "the Job does not install " + packages
    return json.loads(text.replace(packages, "<pip packages>"))


def test_investigator_job(event_watcher):
    job = event_watcher.build_investigator_job(INV, PAYLOAD)
    pod = job["spec"]["template"]["spec"]
    assert pod["serviceAccountName"] == "platform-health-agent-reader"
    assert job["spec"]["activeDeadlineSeconds"] == 600
    check_golden("investigator_job.json.golden", without_pins(job, event_watcher.INVESTIGATOR_PIP_PACKAGES))


def test_remediator_job(backend):
    job = backend.build_remediator_job(INV)
    pod = job["spec"]["template"]["spec"]
    assert pod["serviceAccountName"] == "platform-health-agent-writer"
    assert job["metadata"]["name"] == "remediator-1234abcd"
    check_golden("remediator_job.json.golden", without_pins(job, backend.REMEDIATOR_PIP_PACKAGES))


def test_jobs_share_mounts_and_hardening(event_watcher, backend):
    inv = event_watcher.build_investigator_job(INV, PAYLOAD)["spec"]["template"]["spec"]
    rem = backend.build_remediator_job(INV)["spec"]["template"]["spec"]
    assert inv["volumes"] == rem["volumes"]
    assert inv["containers"][0]["volumeMounts"] == rem["containers"][0]["volumeMounts"]
    for c in inv["containers"] + rem["containers"]:
        sc = c["securityContext"]
        assert sc["runAsNonRoot"] and not sc["allowPrivilegeEscalation"]


def test_kiro_cli_is_pinned_by_config(event_watcher):
    command = event_watcher.build_investigator_job(INV, PAYLOAD)["spec"]["template"]["spec"]["initContainers"][0]["args"][0]
    assert "bash -s -- --version 3.10.1" in command
    assert "latest" not in command


def test_kiro_cli_version_is_validated():
    assert jobs._kiro_installer_args("3.10.1") == " -s -- --version 3.10.1"
    assert jobs._kiro_installer_args("latest") == ""
    for bad in ("3.10", "3.10.1; touch /tmp/x", "v3.10.1"):
        try:
            jobs._kiro_installer_args(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad!r}")


def test_the_default_kiro_cli_version_is_the_configured_one():
    """One pin in the ConfigMap and one fallback in the code: they must agree."""
    import os
    import yaml
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pha-config.yaml")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)["data"]
    assert data["KIRO_CLI_VERSION"] == jobs.DEFAULT_KIRO_CLI_VERSION
