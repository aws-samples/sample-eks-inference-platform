"""What a commit to the workloads repository can create, and where.

Models are served from the `inference` namespace only, and teams are onboarded
in `ai-platform` only. Argo CD used to accept every workload kind in every
one of `ai-platform`, `inference` and `team-*`: an `AITeam` or a `BedrockModel`
could be committed in a directory meant for one team's models. Each directory
now has a project that allows exactly its kinds in exactly its namespace:

  workloads/models/inference, workloads/scale-models -> model kinds, `inference`
  workloads/teams                                    -> AITeam, `ai-platform`

Write access to the workloads repository is operator access: nothing in the
platform separates two people who can commit to the same directory, and the
documents must not promise that it does.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "argocd/bootstrap"
REPO = "https://example.com/org/workloads.git"
MODEL_KINDS = {("kro.run", "VLLMEndpoint"), ("kro.run", "LLMDEndpoint"),
               ("kro.run", "LLMDDisaggEndpoint"), ("kro.run", "MultiNodeEndpoint"),
               ("bedrock.ai-platform", "BedrockModel")}


def _docs(name: str) -> list[dict]:
    """A bootstrap template as YAML documents, without needing helm: the chart
    only sets the repo URL and revision; the rest is Argo CD's own templating."""
    text = (CHART / "templates" / name).read_text(encoding="utf-8")
    text = re.sub(r"^\{\{-.*\}\}\n", "", text, flags=re.M)
    text = re.sub(r"\{\{`(.*?)`\}\}", r"\1", text)
    text = (text.replace("{{ $wr | quote }}", f'"{REPO}"').replace("{{ $wr }}", REPO)
            .replace("{{ $rev }}", "main"))
    assert "{{ $" not in text, "a chart value this test does not know"
    return [d for d in yaml.safe_load_all(text) if d]


def _project(name: str) -> dict:
    return next(d for d in _docs("projects.yaml") if d["metadata"]["name"] == name)


def _appset(name: str) -> dict:
    return next(d for d in _docs("workloads.yaml") if d["metadata"]["name"] == name)


def _namespaces(project: dict) -> set[str]:
    return {d["namespace"] for d in project["spec"]["destinations"]}


def _kinds(project: dict) -> set[tuple[str, str]]:
    return {(k["group"], k["kind"]) for k in project["spec"]["namespaceResourceWhitelist"]}


class TestProjects:
    def test_model_kinds_are_allowed_in_inference_only(self) -> None:
        project = _project("ai-platform-workloads")
        assert _namespaces(project) == {"inference"}
        assert _kinds(project) == MODEL_KINDS

    def test_teams_are_allowed_in_ai_platform_only(self) -> None:
        project = _project("ai-platform-teams")
        assert _namespaces(project) == {"ai-platform"}
        assert _kinds(project) == {("kro.run", "AITeam")}

    @pytest.mark.parametrize("name", ["ai-platform-workloads", "ai-platform-teams"])
    def test_a_project_takes_only_the_workloads_repo_and_no_cluster_wide_kind(self, name: str) -> None:
        spec = _project(name)["spec"]
        assert spec["sourceRepos"] == [REPO]
        assert spec["clusterResourceWhitelist"] == []
        assert spec["sourceNamespaces"] == ["argocd"]

    @pytest.mark.parametrize("name", ["ai-platform-workloads", "ai-platform-teams"])
    def test_a_destination_is_matched_by_server_and_by_name(self, name: str) -> None:
        # Self-managed Argo CD reports the cluster by URL, the EKS capability by name.
        dests = _project(name)["spec"]["destinations"]
        assert {("server" in d, "name" in d) for d in dests} == {(True, False), (False, True)}

    def test_no_project_reaches_a_team_namespace(self) -> None:
        for doc in _docs("projects.yaml"):
            assert not any(ns.startswith("team-") for ns in _namespaces(doc)), doc["metadata"]["name"]

    def test_projects_exist_before_the_applications_that_name_them(self) -> None:
        for doc in _docs("projects.yaml"):
            assert doc["metadata"]["annotations"]["argocd.argoproj.io/sync-wave"] == "-1"


class TestApplications:
    def test_models_come_from_the_inference_directory_only(self) -> None:
        appset = _appset("workloads-models")
        (generator,) = appset["spec"]["generators"]
        assert generator == {"list": {"elements": [
            {"name": "models-inference", "path": "workloads/models/inference", "namespace": "inference"}]}}

    def test_the_models_application_keeps_its_name_and_namespace(self) -> None:
        # Existing installs have `models-inference`; a new name would delete and
        # recreate the Application, and its models with it.
        template = _appset("workloads-models")["spec"]["template"]
        assert template["metadata"]["name"] == "{{.name}}"
        assert template["spec"]["source"]["path"] == "{{.path}}"
        assert template["spec"]["destination"]["namespace"] == "{{.namespace}}"
        assert template["spec"]["project"] == "ai-platform-workloads"

    def test_the_models_application_exists_with_no_model(self) -> None:
        """The Application used to come from a git directory generator, and the
        directory held model files only: removing the last model removed the
        directory, the ApplicationSet deleted the Application, and that deletion
        removed the model. A model deployed while the deletion ran was created,
        deleted with it, and created again minutes later, or never when the
        earlier sync was still running (end-to-end test, 2026-12-11: a model
        pushed 6 s after the last one was removed did not exist 25 minutes
        later). The Application is now always there: a list
        generator, and a file that keeps the directory in git."""
        (generator,) = _appset("workloads-models")["spec"]["generators"]
        assert "git" not in generator
        # In git, not only on disk: a file that is not committed keeps nothing.
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "workloads/models/inference/README.md"],
                                 cwd=ROOT, capture_output=True, text=True)
        assert tracked.returncode == 0, "without a file the directory is not in git: 'app path does not exist'"

    def test_removing_the_last_model_by_commit_alone_removes_it(self) -> None:
        # Without allowEmpty, automated sync refuses a sync that leaves the
        # Application with no resources, and the last model keeps running.
        automated = _appset("workloads-models")["spec"]["template"]["spec"]["syncPolicy"]["automated"]
        assert automated == {"prune": True, "selfHeal": True, "allowEmpty": True}

    def test_each_directory_runs_under_its_own_project(self) -> None:
        appset = _appset("workloads")
        elements = {e["name"]: e for e in appset["spec"]["generators"][0]["list"]["elements"]}
        assert {n: (e["path"], e["namespace"], e["project"]) for n, e in elements.items()} == {
            "teams": ("workloads/teams", "ai-platform", "ai-platform-teams"),
            "scale-models": ("workloads/scale-models", "inference", "ai-platform-workloads"),
        }
        assert appset["spec"]["template"]["spec"]["project"] == "{{.project}}"

    @pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
    def test_the_chart_renders(self) -> None:
        out = subprocess.run(["helm", "template", "bootstrap", str(CHART), "--set", f"repoURL={REPO}"],
                             capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr
        rendered = [d for d in yaml.safe_load_all(out.stdout) if d]
        projects = {d["metadata"]["name"] for d in rendered if d["kind"] == "AppProject"}
        assert projects == {"ai-platform-workloads", "ai-platform-teams"}


class TestDocuments:
    TEAM_DIRECTORY = re.compile(r"workloads/models/team-")
    FILES = ["README.md", "workloads/models/README.md", "platform/config/kro/team-onboarding.yaml",
             "platformctl", "ops/lib/recommend_instance/cli.py", "platform/services/litellm-sync/README.md",
             "argocd/bootstrap/templates/workloads.yaml", "argocd/bootstrap/templates/projects.yaml"]

    @pytest.mark.parametrize("rel", FILES)
    def test_no_document_sends_a_team_to_its_own_models_directory(self, rel: str) -> None:
        assert not self.TEAM_DIRECTORY.search((ROOT / rel).read_text(encoding="utf-8")), rel

    @pytest.mark.parametrize("rel", FILES + [
        "argocd/bootstrap/values.yaml", "terraform/00.global/vars/example.tfvars",
        "terraform/00.global/vars/example-esc.tfvars", "terraform/30.eks/30.cluster/variables.tf"])
    def test_no_document_offers_the_workloads_repo_to_tenants(self, rel: str) -> None:
        text = " ".join((ROOT / rel).read_text(encoding="utf-8").split()).lower()
        assert "tenant-owned" not in text, rel
        assert not re.search(r"teams get write", text), rel

    @pytest.mark.parametrize("rel", [
        "argocd/bootstrap/values.yaml", "terraform/00.global/vars/example.tfvars",
        "terraform/00.global/vars/example-esc.tfvars", "terraform/30.eks/30.cluster/variables.tf"])
    def test_the_setting_for_a_separate_repo_says_who_may_write_to_it(self, rel: str) -> None:
        text = " ".join((ROOT / rel).read_text(encoding="utf-8").replace("#", " ").split()).lower()
        assert "operator access" in text, rel

    def test_the_readme_says_who_a_committer_is(self) -> None:
        text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
        assert "Write access to the workloads repository is operator access" in text

    def test_the_models_guide_says_it_too(self) -> None:
        text = " ".join((ROOT / "workloads/models/README.md").read_text(encoding="utf-8").split())
        assert "operator access" in text
        assert "tenant-owned" not in text


class TestModelCache:
    """Model pods read the weight cache; nothing in the platform writes it from
    a pod. With write access one model's pod could replace the weights another
    model loads on its next start."""

    def _policy(self) -> str:
        text = (ROOT / "terraform/30.eks/30.cluster/capabilities.tf").read_text(encoding="utf-8")
        m = re.search(r'resource "aws_iam_role_policy" "inference_worker_s3_cache" \{\n.*?\n\}\n', text, flags=re.S)
        assert m, "the worker's cache policy was not found"
        return "\n".join(ln for ln in m.group(0).splitlines() if not ln.lstrip().startswith("#"))

    def test_the_worker_role_cannot_write_or_delete(self) -> None:
        granted = " ".join(re.findall(r"^\s*Action\s*=\s*(.+)$", self._policy(), flags=re.M))
        assert set(re.findall(r"s3:[A-Za-z*]+", granted)) == {"s3:GetObject", "s3:ListBucket"}

    def test_it_still_reads_and_lists_the_cache(self) -> None:
        policy = self._policy()
        assert '/hf/*"' in policy
        assert '"s3:prefix" = ["hf/*"' in policy
