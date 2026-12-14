"""Tests for the GitOps helpers — focused on the hf-token Secret creation, which
must never place the token on a kubectl argv (readable via /proc/<pid>/cmdline)."""

import base64
import json

import pytest

from recommend_instance import gitops


class _C:
    """Stub colour palette — _ensure_hf_token_secret only reads these attrs."""
    RESET = YELLOW = GREEN = DIM = RED = BOLD = CYAN = ""


TOKEN = "hf_sekret_TOKEN_do_not_leak_123"


class TestHfTokenSecret:
    def test_token_never_on_argv_and_applied_as_base64(self, monkeypatch):
        calls = []

        class _Result:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(args, **kwargs):
            calls.append((args, kwargs))
            return _Result()

        monkeypatch.setattr(gitops.shutil, "which", lambda _cmd: "/usr/bin/kubectl")
        monkeypatch.setattr(gitops.subprocess, "run", fake_run)

        gitops._ensure_hf_token_secret("inference", TOKEN, "/tmp", _C)

        # Exactly one kubectl call: `apply -f -` (no `create secret --from-literal`).
        assert len(calls) == 1, calls
        argv, kwargs = calls[0]
        assert argv[:2] == ["kubectl", "apply"]
        assert "-f" in argv and "-" in argv
        # The token appears NOWHERE on the command line.
        assert not any(TOKEN in str(a) for a in argv), argv
        # It reaches kubectl only via stdin, base64-encoded in a Secret manifest.
        manifest = json.loads(kwargs["input"])
        assert manifest["kind"] == "Secret"
        assert manifest["metadata"]["name"] == "hf-token"
        assert base64.b64decode(manifest["data"]["token"]).decode() == TOKEN
        # And the raw token is not present verbatim in the stdin payload.
        assert TOKEN not in kwargs["input"]

    def test_no_kubectl_makes_no_calls(self, monkeypatch):
        calls = []
        monkeypatch.setattr(gitops.shutil, "which", lambda _cmd: None)
        monkeypatch.setattr(gitops.subprocess, "run",
                            lambda *a, **k: calls.append((a, k)))
        gitops._ensure_hf_token_secret("inference", TOKEN, "/tmp", _C)
        assert calls == []  # prints a manual fallback; never shells the token


class TestArgocdSync:
    """Deploy/undeploy ask Argo CD to sync the app at the pushed commit. The
    models Application always exists (a list generator since v2026.12.2), so
    there is no ApplicationSet to refresh first."""

    def _capture(self, monkeypatch, patch_rc=0, patch_err=""):
        calls = []

        def fake_run(args, cwd):
            calls.append(args)
            if args[:2] == ["kubectl", "patch"]:
                return gitops.subprocess.CompletedProcess(args, patch_rc, "", patch_err)
            return gitops.subprocess.CompletedProcess(args, 0, "abc1234\n", "")

        monkeypatch.setattr(gitops.shutil, "which", lambda _cmd: "/usr/bin/kubectl")
        monkeypatch.setattr(gitops, "_run", fake_run)
        return calls

    @pytest.mark.parametrize("app", ["models-inference", gitops.ARGOCD_SCALE_MODELS_APP])
    def test_the_sync_is_pinned_to_the_pushed_commit_and_prunes(self, monkeypatch, capsys, app):
        calls = self._capture(monkeypatch)
        gitops._argocd_sync("/repo", gitops._palette(False), app)
        (patch,) = [a for a in calls if a[:2] == ["kubectl", "patch"]]
        assert patch[2:4] == ["application", app]
        assert json.loads(patch[patch.index("-p") + 1])["operation"]["sync"] == {"prune": True, "revision": "abc1234"}
        assert not [a for a in calls if "applicationset" in a]
        assert "sync triggered" in capsys.readouterr().out

    def test_an_application_that_is_not_there_yet_is_said_plainly(self, monkeypatch, capsys):
        self._capture(monkeypatch, patch_rc=1, patch_err='applications.argoproj.io "models-inference" not found')
        gitops._argocd_sync("/repo", gitops._palette(False), "models-inference")
        out = capsys.readouterr().out
        assert "does not exist" in out and "./platformctl status" in out



class TestTheModelsDirectoryStaysInGit:
    """Git keeps no empty directory, and Argo CD syncs nothing for an
    application whose directory is not in git: the last model removed would
    keep running. --undeploy leaves a file behind when it removes the last one
    (the platform's repository ships it; a separate workloads repository may
    not have it)."""

    def test_the_last_model_removed_leaves_the_keep_file(self, tmp_path):
        d = tmp_path / "workloads/models/inference"
        d.mkdir(parents=True)                                   # the model file is already removed
        rel = gitops._keep_dir_in_git(str(tmp_path), "workloads/models/inference/qwen.yaml")
        assert rel == "workloads/models/inference/README.md"
        assert (d / "README.md").read_text() == gitops.KEEP_FILE_TEXT
        assert not gitops.KEEP_FILE.endswith((".yaml", ".yml", ".json"))    # Argo CD must not read it

    def test_a_directory_git_already_dropped_is_made_again(self, tmp_path):
        rel = gitops._keep_dir_in_git(str(tmp_path), "workloads/models/inference/qwen.yaml")
        assert rel and (tmp_path / rel).is_file()

    @pytest.mark.parametrize("other", ["README.md", "llama.yaml"])
    def test_a_directory_that_still_has_a_file_is_left_alone(self, tmp_path, other):
        d = tmp_path / "workloads/models/inference"
        d.mkdir(parents=True)
        (d / other).write_text("kept")
        assert gitops._keep_dir_in_git(str(tmp_path), "workloads/models/inference/qwen.yaml") is None
        assert sorted(f.name for f in d.iterdir()) == [other] and (d / other).read_text() == "kept"

    def test_the_keep_file_is_committed_with_the_removal(self):
        # (_git_commit_push itself is closed to tests: tests/conftest.py.)
        model, keep = "workloads/models/inference/qwen.yaml", "workloads/models/inference/README.md"
        assert gitops._commit_paths(model, keep) == [model, keep]
        assert gitops._commit_paths(model, None) == [model]
