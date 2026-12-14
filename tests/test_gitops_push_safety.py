"""`--deploy` pushes a whole branch, so it must not send unrelated commits or
push a branch Argo CD does not sync."""

import os
import subprocess
from pathlib import Path

from shell_helpers import function as _function


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True)


def _repo(tmp_path: Path) -> Path:
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    work = tmp_path / "work"
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)
    _git(work, "config", "user.email", "test@example.com")
    _git(work, "config", "user.name", "Test")
    (work / "f").write_text("one\n")
    _git(work, "add", "f")
    _git(work, "commit", "-qm", "first")
    _git(work, "remote", "add", "origin", str(remote))
    _git(work, "push", "-qu", "origin", "main")
    return work


def _check(work: Path, expected: str = "main") -> subprocess.CompletedProcess:
    script = (_function("check_gitops_push_safe")
              + '\ndie(){ echo "DIE $*"; exit 1; }\n'
              + 'warn(){ echo "WARN $*"; }\n'
              + 'check_gitops_push_safe "$EXPECTED"\n')
    env = {**os.environ, "REPO_ROOT": str(work), "EXPECTED": expected}
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=30)


def test_clean_branch_at_its_upstream_may_deploy(tmp_path):
    assert _check(_repo(tmp_path)).returncode == 0


def test_unpushed_commits_are_refused(tmp_path):
    work = _repo(tmp_path)
    (work / "f").write_text("two\n")
    _git(work, "commit", "-qam", "unrelated local work")
    r = _check(work)
    assert r.returncode == 1
    assert "1 commit(s) that are not on origin/main" in r.stdout
    assert "unrelated local work" in r.stderr


def test_a_branch_that_is_not_the_gitops_revision_is_refused(tmp_path):
    work = _repo(tmp_path)
    _git(work, "checkout", "-qb", "feature")
    _git(work, "push", "-qu", "origin", "feature")
    r = _check(work, expected="main")
    assert r.returncode == 1 and "gitops_revision" in r.stdout


def test_a_branch_without_an_upstream_is_refused(tmp_path):
    work = _repo(tmp_path)
    _git(work, "checkout", "-qb", "local-only")
    r = _check(work, expected="")
    assert r.returncode == 1 and "no upstream" in r.stdout