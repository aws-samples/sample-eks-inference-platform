"""ops/lib/tunnel.sh with stub commands: which port forwards it starts.

With EKS Managed Capabilities (eks_capabilities = true) Argo CD runs in the AWS
control plane, so the cluster has no argocd-server Service. The tunnel must
still forward the other UIs, and say where Argo CD's UI is. Self-managed Argo
CD keeps its forward on :8090.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TUNNEL = ROOT / "ops" / "lib" / "tunnel.sh"

KUBECTL = """#!/usr/bin/env bash
case "$*" in
  "config view"*) echo "ai-platform-test" ;;
  *"svc argocd-server"*)
    if [ -n "${STUB_ARGOCD:-}" ]; then echo 10.0.0.5; else
      echo 'Error from server (NotFound): services "argocd-server" not found' >&2; exit 1; fi ;;
  *"ports[0].port"*) echo 4180 ;;
  *"get svc"*) echo 10.0.0.1 ;;
  *) exit 0 ;;
esac
"""
AWS = """#!/usr/bin/env bash
case "$1 $2" in
  "ec2 describe-instances") echo i-0123456789abcdef0 ;;
  "ssm start-session") echo "$*" >> "$STUB_LOG" ;;
esac
"""
# The watchdog's first `sleep 30` ends the run: by then every forward was started.
SLEEP = """#!/usr/bin/env bash
[ "$1" = 30 ] && kill -TERM "$PPID"
exit 0
"""
NOOP = "#!/usr/bin/env bash\nexit 0\n"


def _run(tmp_path: Path, argocd: bool) -> tuple[subprocess.CompletedProcess, list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {"kubectl": KUBECTL, "aws": AWS, "sleep": SLEEP, "session-manager-plugin": NOOP,
             "curl": NOOP, "lsof": NOOP, "pgrep": NOOP}
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text(body)
        path.chmod(0o755)
    log = tmp_path / "forwards.log"
    env = {**os.environ, "PATH": f"{bin_dir}:/usr/bin:/bin", "STUB_LOG": str(log)}
    if argocd:
        env["STUB_ARGOCD"] = "1"
    result = subprocess.run(["bash", str(TUNNEL)], env=env, capture_output=True, text=True, timeout=60)
    forwards = log.read_text().splitlines() if log.exists() else []
    return result, forwards


def _local_ports(forwards: list[str]) -> set[str]:
    return {f.split('"localPortNumber":["')[1].split('"')[0] for f in forwards}


@pytest.mark.skipif(not Path("/bin/bash").exists(), reason="needs bash")
def test_managed_argocd_the_other_uis_are_forwarded_and_argocds_url_named(tmp_path: Path) -> None:
    result, forwards = _run(tmp_path, argocd=False)
    assert _local_ports(forwards) == {"8080", "4000", "3000", "9090"}, result.stdout + result.stderr
    assert "localhost:8090" not in result.stdout
    assert "argocd_url" in result.stdout


@pytest.mark.skipif(not Path("/bin/bash").exists(), reason="needs bash")
def test_self_managed_argocd_is_forwarded_on_8090(tmp_path: Path) -> None:
    result, forwards = _run(tmp_path, argocd=True)
    assert _local_ports(forwards) == {"8080", "4000", "3000", "9090", "8090"}, result.stdout + result.stderr
    assert "https://localhost:8090" in result.stdout
