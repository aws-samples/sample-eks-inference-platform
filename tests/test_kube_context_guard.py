"""`down` and `upgrade` act on a cluster through the kubectl context named after
the environment. The name alone proves nothing: another fork's environment, or
the same one in another region, can own a context called `dev`. `down` deletes
every Application, model and Ingress through that context, so it must point at
this environment's cluster or the in-cluster steps are skipped.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from shell_helpers import function as _function

ROOT = Path(__file__).resolve().parents[1]
CLUSTER = "ai-platform-dev"
ARN = "arn:aws:eks:eu-central-1:123456789012:cluster/"

FAKE_KUBECTL = """#!/bin/sh
# `kubectl config view -o jsonpath=...` for the context named in the query.
case "$*" in
  *"config view"*) printf '%s' "$CONTEXT_CLUSTER" ;;
esac
"""


def _points_at(tmp_path: Path, context_cluster: str, region: str = "eu-central-1") -> bool:
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(FAKE_KUBECTL)
    kubectl.chmod(0o755)
    script = _function("_context_is_cluster") + f'_context_is_cluster dev "{CLUSTER}"\n'
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "CONTEXT_CLUSTER": context_cluster,
           "AWS_REGION": region}
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=30)
    return result.returncode == 0


def test_the_environments_own_cluster_is_accepted(tmp_path: Path) -> None:
    assert _points_at(tmp_path, ARN + CLUSTER)


@pytest.mark.parametrize("other", [
    ARN + "ai-platform-dev2",                                         # a sibling environment
    ARN + "ai-platform-dev-eu",
    ARN + "my-ai-platform-dev",                                       # another fork's prefix
    ARN + "other-dev",
    "arn:aws:eks:us-east-1:123456789012:cluster/" + CLUSTER,          # same name, another region
    "",                                                               # no context of that name
])
def test_any_other_cluster_is_refused(tmp_path: Path, other: str) -> None:
    assert not _points_at(tmp_path, other)


def test_down_checks_the_context_before_it_deletes_anything() -> None:
    body = _function("_predown_drain")
    guard = body.index('_context_is_cluster "$env" "$cluster"')
    assert guard < body.index("delete applicationset")
    assert guard < body.index("get namespace argocd")


def test_the_teardown_watchdog_only_touches_the_right_cluster() -> None:
    body = _function("_teardown_watchdog")
    guard = body.index('_context_is_cluster "$env" "$cluster"')
    assert guard < body.index('_strip_teardown_finalizers "$env"')
    assert guard < body.index('_force_delete_stranded_pods "$env"')


def test_upgrade_refuses_a_context_that_points_elsewhere() -> None:
    body = _function("cmd_upgrade")
    assert body.index("_context_is_cluster") < body.index("get --raw /readyz"), \
        "the context must be checked before the upgrade talks to the cluster"


FAKE_CURRENT_KUBECTL = """#!/bin/sh
case "$*" in
  *"config current-context"*) printf '%s' "$CURRENT_CONTEXT" ;;
  *"config view"*) printf '%s' "$CONTEXT_CLUSTER" ;;
esac
"""


def _require_current(tmp_path: Path, current: str, context_cluster: str, region: str = "eu-central-1") -> subprocess.CompletedProcess:
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(FAKE_CURRENT_KUBECTL)
    kubectl.chmod(0o755)
    script = (_function("_context_is_cluster") + _function("_require_current_cluster")
              + 'die(){ echo "DIE $*"; exit 1; }\n'
              + f'_require_current_cluster dev "{CLUSTER}"\n')
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "CURRENT_CONTEXT": current,
           "CONTEXT_CLUSTER": context_cluster, "AWS_REGION": region}
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=30)


def test_deploy_requires_the_env_context(tmp_path: Path) -> None:
    r = _require_current(tmp_path, "dev", ARN + CLUSTER)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("current,cluster", [
    ("other", ARN + CLUSTER),
    ("dev", ARN + "ai-platform-dev2"),
    ("dev", "arn:aws:eks:us-east-1:123456789012:cluster/" + CLUSTER),
])
def test_deploy_refuses_a_context_that_is_not_the_env_cluster(tmp_path: Path, current: str, cluster: str) -> None:
    r = _require_current(tmp_path, current, cluster)
    assert r.returncode == 1 and "./platformctl use dev" in r.stdout, r.stdout + r.stderr


def test_new_model_checks_the_cluster_and_git_branch_before_deploying() -> None:
    body = _function("cmd_new_model")
    assert body.index('_require_current_cluster "$env" "$(cluster_of "$env")"') < body.index("exec python3")
    assert body.index('check_gitops_push_safe "$(tfvar_gitops_revision "$env")"') < body.index("exec python3")


def test_deploy_flags_cannot_be_abbreviated_past_the_check() -> None:
    """cmd_new_model looks for the exact flags; argparse would otherwise accept --dep."""
    from recommend_instance import cli
    for short in (["--dep"], ["--undep", "m"], ["--stat", "m"]):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["org/model", *short])
    assert cli.build_parser().parse_args(["org/model", "--deploy"]).deploy is True


def _new_model(tmp_path: Path, args: str, *, env: str = "dev", current: str = "dev",
               context_cluster: str = ARN + CLUSTER) -> subprocess.CompletedProcess:
    """cmd_new_model with the checks it runs, up to the point where it would start Python."""
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(FAKE_CURRENT_KUBECTL)
    kubectl.chmod(0o755)
    python = tmp_path / "python3"
    python.write_text("#!/bin/sh\necho STARTED \"$@\"\n")
    python.chmod(0o755)
    vars_dir = tmp_path / "terraform/00.global/vars"
    vars_dir.mkdir(parents=True, exist_ok=True)
    (vars_dir / "dev.tfvars").write_text(
        'region = "eu-central-1"\nshared_config = {\n  resources_prefix = "ai-platform"\n}\n')
    text = (ROOT / "platformctl").read_text(encoding="utf-8")
    helpers = "\n".join(line for line in text.splitlines() if line.startswith(
        ("tfvar_region()", "tfvar_prefix()", "tfvar_kubernetes_version()", "tfvar_gitops_revision()",
         "cluster_of()", "pin_region()")))
    script = (f'set -euo pipefail\nTF_DIR="{tmp_path}/terraform"\nLIB_DIR="{tmp_path}"\n'
              'die(){ echo "DIE $*"; exit 1; }\nwarn(){ :; }\nneed(){ :; }\nenv_source(){ echo test; }\n'
              f'resolve_env(){{ [ -n "{env}" ] && echo "{env}"; }}\n'
              'model_cache_bucket(){ :; }\ncheck_gitops_push_safe(){ echo "GIT-CHECK $*"; }\n'
              + helpers + "\n" + _function("_context_is_cluster") + _function("_require_current_cluster")
              + _function("cmd_new_model") + f"cmd_new_model {args}\n")
    environ = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "CURRENT_CONTEXT": current,
               "CONTEXT_CLUSTER": context_cluster}
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=environ, timeout=30)


def test_a_preview_needs_no_cluster(tmp_path: Path) -> None:
    r = _new_model(tmp_path, "org/model", current="elsewhere", context_cluster="")
    assert r.returncode == 0 and "STARTED" in r.stdout and "GIT-CHECK" not in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("args, git_check", [("org/model --deploy", True), ("--undeploy m", True),
                                             ("--undeploy=m", True), ("--status m", False), ("--status=m", False)])
def test_deploy_undeploy_and_status_check_the_cluster_first(tmp_path: Path, args: str, git_check: bool) -> None:
    ok = _new_model(tmp_path, args)
    assert ok.returncode == 0 and "STARTED" in ok.stdout, ok.stdout + ok.stderr
    assert ("GIT-CHECK" in ok.stdout) is git_check
    wrong = _new_model(tmp_path, args, current="elsewhere")
    assert wrong.returncode == 1 and "./platformctl use dev" in wrong.stdout and "STARTED" not in wrong.stdout


def test_deploy_without_an_environment_is_refused(tmp_path: Path) -> None:
    r = _new_model(tmp_path, "org/model --deploy", env="")
    assert r.returncode == 1 and "which environment" in r.stdout and "STARTED" not in r.stdout
