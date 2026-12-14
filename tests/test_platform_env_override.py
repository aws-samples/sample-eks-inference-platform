"""PLATFORM_ENV in the shell wins over `./platformctl use`: say so, every time it matters.

Live (2026-12-07): `use bench` reported success while the shell still exported
PLATFORM_ENV=stockholm (an env torn down, its tfvars removed). `status` then
blamed the kubectl context ("active env is 'stockholm' ... context points at
ai-platform-bench"), and `new-model` exited without a line (tfvars missing).
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "platformctl").read_text(encoding="utf-8")


def _function(name: str) -> str:
    m = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", TEXT, flags=re.S | re.M)
    assert m, name
    return m.group(0)


def _line(prefix: str) -> str:
    return next(line for line in TEXT.splitlines() if line.startswith(prefix)) + "\n"


def _run(tmp_path: Path, body: str, env: dict) -> subprocess.CompletedProcess:
    vars_dir = tmp_path / "00.global" / "vars"
    vars_dir.mkdir(parents=True, exist_ok=True)
    (vars_dir / "bench.tfvars").write_text('region = "us-west-2"\nkubernetes_version = "1.37"\n')
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    script = (f'set -euo pipefail\nTF_DIR="{tmp_path}"\nLIB_DIR="{tmp_path}"\nCLUSTER_STAGE=x\nREPO_ROOT="{tmp_path}"\n'
              f'STATE_DIR="{state}"\nACTIVE_ENV_FILE="{state}/active-env"\nc_bold=; c_rst=; c_dim=\n'
              'ok(){ echo "OK $*"; }\nwarn(){ echo "WARN $*" >&2; }\ndie(){ echo "DIE $*" >&2; exit 1; }\nneed(){ :; }\n'
              'require_tfvars(){ [ -f "${TF_DIR}/00.global/vars/${1}.tfvars" ] || die "no tfvars for $1"; }\n'
              'cluster_of(){ echo "ai-platform-$1"; }\naws(){ return 0; }\nmodel_cache_bucket(){ :; }\npin_region(){ :; }\n'
              + _function("resolve_env") + _function("env_source")
              + _line("tfvar_region()") + _line("tfvar_kubernetes_version()")
              + _function("cmd_use") + _function("cmd_new_model") + body)
    e = {k: v for k, v in os.environ.items() if k != "PLATFORM_ENV"}
    e.update(env)
    (tmp_path / "recommend-instance.py").write_text('print("RECOMMENDER RAN")\n')
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=e, timeout=30)


def test_use_warns_when_platform_env_overrides_it(tmp_path):
    r = _run(tmp_path, "cmd_use bench\n", {"PLATFORM_ENV": "stockholm"})
    assert r.returncode == 0, r.stderr
    assert "OK Active env" in r.stdout
    assert "PLATFORM_ENV=stockholm" in r.stderr and "unset PLATFORM_ENV" in r.stderr


def test_use_is_quiet_when_platform_env_agrees_or_is_unset(tmp_path):
    assert "PLATFORM_ENV" not in _run(tmp_path, "cmd_use bench\n", {"PLATFORM_ENV": "bench"}).stderr
    assert "PLATFORM_ENV" not in _run(tmp_path, "cmd_use bench\n", {}).stderr


def test_the_env_source_is_named(tmp_path):
    r = _run(tmp_path, 'echo "SRC=$(env_source)"\n', {"PLATFORM_ENV": "stockholm"})
    assert "SRC=$PLATFORM_ENV" in r.stdout
    r = _run(tmp_path, 'cmd_use bench >/dev/null; echo "SRC=$(env_source)"\n', {})
    assert "SRC=./platformctl use" in r.stdout


def test_new_model_says_when_the_env_has_no_tfvars_and_still_runs(tmp_path):
    r = _run(tmp_path, "cmd_new_model org/m\n", {"PLATFORM_ENV": "stockholm"})
    assert r.returncode == 0 and "RECOMMENDER RAN" in r.stdout, r.stdout + r.stderr
    assert "stockholm" in r.stderr and "$PLATFORM_ENV" in r.stderr, r.stderr


def test_the_context_warning_names_the_source():
    body = _function("warn_context_mismatch")
    assert "env_source" in body
