"""Before a deploy: can the account launch the nodes? After it: does the model answer?

- quotas.py: EC2 limits the vCPUs of running G and P instances per account and
  region (On-Demand and Spot apart). Past the quota Karpenter cannot launch the
  node and the pod stays Pending; new-model says so, with the increase request.
- rollout.py: --deploy follows the model through ArgoCD, the GPU node, the
  image, the weights and the engine to a test request, and stops with the
  cause and the fix when it is stuck. --status NAME does the same later.
"""
# ruff: noqa: F811  (new_model is a fixture imported from test_default_output)
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from recommend_instance import catalog, gitops, quotas, rollout
from recommend_instance.ux import _palette
from test_default_output import dense, new_model  # noqa: F401  (fixture)

C = _palette(False)
# conftest stubs these for every test (no AWS, no git push); these tests call
# the real ones with AWS and git faked.
REAL_CHECK, REAL_DEPLOY = quotas.check, gitops.deploy_model
NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def _inst(name):
    return next(i for i in catalog.INSTANCES if i.name == name)


# --------------------------------------------------------------------------- #
# Quotas                                                                      #
# --------------------------------------------------------------------------- #

class FakeSession:
    def __init__(self, quota: dict[str, float], running: list[dict] | None = None, fail: Exception | None = None):
        self.quota, self.running, self.fail = quota, running or [], fail

    def client(self, name, region_name=None):
        if self.fail:
            raise self.fail
        return self

    def get_service_quota(self, ServiceCode, QuotaCode):
        return {"Quota": {"Value": self.quota[QuotaCode]}}

    def get_paginator(self, op):
        assert op == "describe_instances"
        return self

    def paginate(self, Filters):
        return [{"Reservations": [{"Instances": self.running}]}]


def _g(on_demand, spot, running=()):
    return FakeSession({"L-DB2E81BA": on_demand, "L-3819A6DF": spot},
                       [{"CpuOptions": {"CoreCount": c // 2, "ThreadsPerCore": 2}, **({"InstanceLifecycle": "spot"}
                                                                                       if s else {})}
                        for c, s in running])


class TestQuotas:
    def test_short_names_the_quota_and_the_request(self):
        inst = _inst("g6e.48xlarge")                          # 192 vCPUs
        q = REAL_CHECK(inst, 1, "us-west-2", session=_g(64, 0, [(32, False)]))
        assert (q.needed, q.room, q.short) == (192, 32, True)
        text = quotas.warning(q, inst, 1, "us-west-2")
        assert "cannot launch g6e.48xlarge in us-west-2" in text and "192 vCPUs" in text
        assert "--quota-code L-DB2E81BA --desired-value 224" in text

    def test_spot_room_is_enough(self):
        # The GPU NodePools allow Spot and On-Demand: either quota can launch it.
        q = REAL_CHECK(_inst("g6e.48xlarge"), 1, "us-west-2", session=_g(0, 256))
        assert not q.short and quotas.warning(q, _inst("g6e.48xlarge"), 1, "us-west-2") == ""

    def test_replicas_count(self):
        q = REAL_CHECK(_inst("g6e.2xlarge"), 10, "us-west-2", session=_g(64, 0))   # 10 x 8 vCPUs
        assert q.needed == 80 and q.short

    def test_unknown_says_nothing(self):
        q = REAL_CHECK(_inst("g6e.2xlarge"), 1, "us-west-2", session=FakeSession({}, fail=RuntimeError("denied")))
        assert q is None and quotas.warning(q, _inst("g6e.2xlarge"), 1, "us-west-2") == ""

    def test_new_model_shows_it(self, new_model, monkeypatch):
        short = quotas.QuotaCheck("g", 8, 0, 0, 0, 0)
        monkeypatch.setattr(quotas, "check", lambda *a, **k: short)
        out = new_model([], dense())
        assert "This account cannot launch" in " ".join(w for w in out.split() if w != "│")
        data = json.loads(new_model(["--json"], dense()))
        assert data["launch_check"]["launchable"] is False and data["launch_check"]["needed_vcpus"] == 8


# --------------------------------------------------------------------------- #
# Rollout: one snapshot at a time                                             #
# --------------------------------------------------------------------------- #

def _pod(name="m-0", *, scheduled=True, ready=False, waiting=None, last=None, restarts=0, labels=None, age_s=60):
    created = (NOW - timedelta(seconds=age_s)).isoformat()
    return {"metadata": {"name": name, "creationTimestamp": created, "labels": labels or {}},
            "spec": {"containers": [{"name": "vllm", "command": ["vllm", "serve"],
                                     "resources": {"limits": {"memory": "20Gi"}}}]},
            "status": {"conditions": [{"type": "PodScheduled", "status": "True" if scheduled else "False"},
                                      {"type": "Ready", "status": "True" if ready else "False"}],
                       "containerStatuses": [{"name": "vllm", "ready": ready, "restartCount": restarts,
                                              "state": {"waiting": waiting} if waiting else {"running": {}},
                                              "lastState": {"terminated": last} if last else {}}]}}


def _claim(itype="g6e.2xlarge", launched=None):
    cond = [{"type": "Launched", **launched}] if launched else []
    return {"metadata": {"name": "gpu-x", "labels": {"node.kubernetes.io/instance-type": itype},
                         "creationTimestamp": NOW.isoformat()}, "status": {"conditions": cond}}


def _app(revision="abc1234def", phase="Succeeded"):
    return {"metadata": {"name": "models-inference"},
            "status": {"sync": {"revision": revision}, "operationState": {"phase": phase, "message": "boom"}}}


def diag(**kw):
    scale_to_zero = kw.pop("scale_to_zero", False)
    return rollout.diagnose(rollout.Snapshot(**kw), sha="abc1234def", now=NOW, scale_to_zero=scale_to_zero)


class TestDiagnose:
    def test_argocd_first(self):
        assert diag(app=_app(revision="0000000")).stage == "ArgoCD is syncing the commit"
        s = diag(app=_app(phase="Failed"))
        assert s.stuck and s.stage == "ArgoCD sync failed"

    def test_no_pods_yet(self):
        assert diag(app=_app()).stage == "waiting for its pods"
        assert diag(app=_app(), scale_to_zero=True).stage == "scaled to zero"

    def test_a_vcpu_quota_is_stuck(self):
        s = diag(app=_app(), pods=[_pod(scheduled=False)],
                 nodeclaims=[_claim(launched={"status": "False", "reason": "LaunchFailed",
                                              "message": "VcpuLimitExceeded: You have requested more vCPU"})])
        assert s.stuck and "vCPU quota cannot launch g6e.2xlarge" in s.stage

    def test_no_capacity_keeps_trying(self):
        s = diag(app=_app(), pods=[_pod(scheduled=False)],
                 nodeclaims=[_claim("p5.48xlarge", {"status": "False", "message": "InsufficientInstanceCapacity"})])
        assert not s.stuck and "no p5.48xlarge capacity" in s.stage and "capacity p5.48xlarge" in s.fix

    def test_no_capacity_between_two_claims_keeps_trying(self):
        # Live, B300 (us-west-2, 2026-12-16): Karpenter deleted the failed claim and the
        # pod's event was all that said why; the node came 10 minutes later by itself.
        event = ("NodeClaim gpu-large-lhgps nominated for this pod failed to launch: creating instance, "
                 "insufficient capacity, with fleet error(s), InsufficientInstanceCapacity: We currently "
                 "do not have sufficient p6-b300.48xlarge capacity in the Availability Zone you requested")
        s = diag(app=_app(), pods=[_pod(scheduled=False, age_s=600)], events={"m-0": event})
        assert not s.stuck and "no GPU capacity" in s.stage and s.detail == "Karpenter keeps trying"

    def test_a_node_on_its_way(self):
        s = diag(app=_app(), pods=[_pod(scheduled=False)], nodeclaims=[_claim()])
        assert (s.stage, s.detail) == ("waiting for a GPU node", "Karpenter is launching g6e.2xlarge")

    def test_nothing_launches_for_long(self):
        event = "Failed to schedule pod, all available instance types exceed limits for nodepool"
        quick = diag(app=_app(), pods=[_pod(scheduled=False, age_s=60)], events={"m-0": event})
        slow = diag(app=_app(), pods=[_pod(scheduled=False, age_s=600)], events={"m-0": event})
        assert not quick.stuck and slow.stuck and slow.detail == event

    def test_the_image(self):
        s = diag(app=_app(), pods=[_pod(waiting={"reason": "ImagePullBackOff", "message": "not found"})])
        assert s.stuck and s.stage == "the image cannot be pulled"

    def test_out_of_host_memory(self):
        s = diag(app=_app(), pods=[_pod(last={"reason": "OOMKilled", "exitCode": 137}, restarts=1)])
        assert s.stuck and "--worker-memory" in s.fix and "limit 20Gi" in s.detail

    def test_a_crash_says_what_the_engine_said(self):
        s = diag(app=_app(), pods=[_pod(waiting={"reason": "CrashLoopBackOff"}, last={"exitCode": 1}, restarts=3)],
                 logs={"m-0": "ValueError: unsupported architecture"})
        assert s.stuck and s.detail == "ValueError: unsupported architecture"

    def test_loading_then_ready(self):
        assert diag(app=_app(), pods=[_pod()]).stage == "loading the model"
        pods = [_pod("p-0", ready=True, labels={"llm-d.ai/role": "prefill"}),
                _pod("d-0", ready=True, labels={"llm-d.ai/role": "decode"})]
        assert diag(app=_app(), pods=pods).ready_pod == "d-0"        # the pool that answers

    def test_a_group_of_nodes_answers_on_its_leader(self):
        pods = [_pod("g-0-1", ready=True, labels={"leaderworkerset.sigs.k8s.io/worker-index": "1"}),
                _pod("g-0", ready=True, labels={"leaderworkerset.sigs.k8s.io/worker-index": "0"})]
        assert diag(app=_app(), pods=pods).ready_pod == "g-0"


class TestFollow:
    def _run(self, snaps, *, answer=(True, "org/m answered 'Hi' in 0.4 s"), limit_s=None):
        it = iter(snaps)
        t = [0.0]

        def clock():
            return t[0]

        def sleep(s):
            t[0] += s if limit_s is None else limit_s
        last = [None]

        def take(*_):
            last[0] = next(it, last[0])
            return last[0]
        return rollout.follow("m", "models-inference", sha="abc1234def", expected_s=300, C=C,
                              clock=clock, sleep=sleep, take=take, ask=lambda pod: answer)

    def test_to_the_first_answer(self, capsys):
        code = self._run([rollout.Snapshot(app=_app(revision="0")), rollout.Snapshot(app=_app()),
                          rollout.Snapshot(app=_app(), pods=[_pod()]),
                          rollout.Snapshot(app=_app(), pods=[_pod(ready=True)])])
        out = capsys.readouterr().out
        assert code == rollout.ANSWERED
        assert out.index("ArgoCD is syncing") < out.index("waiting for its pods") < out.index("loading the model")
        assert "answered 'Hi'" in out

    def test_stuck_says_the_fix(self, capsys):
        code = self._run([rollout.Snapshot(app=_app(), pods=[_pod(waiting={"reason": "ErrImagePull"})])])
        out = capsys.readouterr().out
        assert code == rollout.STUCK and "Fix:" in out and "--undeploy m" in out

    def test_time_limit(self, capsys):
        code = self._run([rollout.Snapshot(app=_app(), pods=[_pod()])], limit_s=rollout.MIN_TIMEOUT_S + 1)
        assert code == rollout.TIMED_OUT and "--status m" in capsys.readouterr().out


class TestWhenToFollow:
    @pytest.mark.parametrize("wait, tty, expected", [(True, False, True), (False, True, False),
                                                     (None, True, True), (None, False, False)])
    def test_flag_else_terminal(self, monkeypatch, wait, tty, expected):
        import argparse
        monkeypatch.setattr("sys.stdout.isatty", lambda: tty)
        assert gitops.should_follow(argparse.Namespace(wait=wait, json=False)) is expected

    def test_bedrock_never_follows_a_rollout(self, monkeypatch):
        import argparse
        monkeypatch.setattr("sys.stdout.isatty", lambda: True)
        assert gitops.should_follow(argparse.Namespace(wait=None, json=False, source="bedrock")) is False
        assert gitops.should_follow(argparse.Namespace(wait=True, json=False, source="bedrock")) is False

    def test_bedrock_status_has_no_rollout(self, monkeypatch, tmp_path, capsys):
        import argparse
        (tmp_path / "workloads/models/inference").mkdir(parents=True)
        (tmp_path / "workloads/models/inference/m.yaml").write_text(
            "kind: BedrockModel\nmetadata:\n  name: m\n  namespace: inference\n")
        monkeypatch.setattr(gitops, "_repo_root", lambda: str(tmp_path))
        assert gitops.status_model("m", argparse.Namespace(json=False, yes=True)) == 0
        out = capsys.readouterr().out
        assert "no serving rollout" in out and "kubectl get bedrockmodel m" in out

    def test_deploy_follows_the_pushed_commit(self, monkeypatch, tmp_path):
        import argparse
        seen = {}
        monkeypatch.setattr(gitops, "_repo_root", lambda: str(tmp_path))
        monkeypatch.setattr(gitops, "_git_commit_push", lambda *a: 0)
        monkeypatch.setattr(gitops, "_argocd_sync", lambda *a: None)
        monkeypatch.setattr(gitops, "_pushed_sha", lambda root: "abc1234def")
        monkeypatch.setattr(rollout, "follow", lambda name, app, **kw: seen.update(name=name, app=app, **kw) or 0)
        args = argparse.Namespace(yes=True, wait=True, json=False, hf_token=None, expected_start_s=420)
        body = "kind: LLMDEndpoint\nspec:\n  minReplicas: 0\n"
        assert REAL_DEPLOY("m", "workloads/models/inference/m.yaml", body, "msg", args) == 0
        assert (seen["name"], seen["app"], seen["sha"], seen["expected_s"], seen["scale_to_zero"]) == \
            ("m", "models-inference", "abc1234def", 420, True)

    def test_status_follows_a_deployed_manifest(self, monkeypatch, tmp_path, capsys):
        import argparse
        (tmp_path / "workloads/models/inference").mkdir(parents=True)
        (tmp_path / "workloads/models/inference/m.yaml").write_text("kind: VLLMEndpoint\nspec:\n  replicas: 1\n")
        monkeypatch.setattr(gitops, "_repo_root", lambda: str(tmp_path))
        seen = {}
        monkeypatch.setattr(rollout, "follow", lambda name, app, **kw: seen.update(name=name, app=app, **kw) or 0)
        assert gitops.status_model("m", argparse.Namespace(json=False)) == 0
        assert (seen["app"], seen["sha"], seen["scale_to_zero"]) == ("models-inference", None, False)


def test_a_claim_not_yet_launched_names_its_candidates():
    pinned = {"metadata": {}, "spec": {"requirements": [
        {"key": "node.kubernetes.io/instance-type", "operator": "In", "values": ["p5.48xlarge"]}]}}
    many = {"metadata": {}, "spec": {"requirements": [
        {"key": "node.kubernetes.io/instance-type", "operator": "In", "values": ["g6e.xlarge", "g6e.2xlarge"]}]}}
    assert rollout._instance_type(pinned) == "p5.48xlarge"
    assert rollout._instance_type(many) == "one of 2 GPU types"


def test_the_claim_karpenter_nominated_for_the_pod(monkeypatch):
    # Several models deploying at once: a claim made after the deploy started
    # may be another model's. Karpenter's Nominated event names the pod's own.
    pod = _pod(scheduled=False)
    mine = {**_claim("p5e.48xlarge"), "metadata": {**_claim("p5e.48xlarge")["metadata"], "name": "gpu-large-a"}}
    other = {**_claim("g7.2xlarge"), "metadata": {**_claim("g7.2xlarge")["metadata"], "name": "gpu-inference-b"}}
    nominated = {"type": "Normal", "reason": "Nominated", "message": "Pod should schedule on: nodeclaim/gpu-large-a"}

    def items(*args):
        if args[0] == "pods":
            return [pod]
        if args[0] == "nodeclaims":
            return [other, mine]
        if args[0] == "events":
            return [nominated]
        return []
    monkeypatch.setattr(rollout, "_items", items)
    monkeypatch.setattr(rollout, "_kubectl", lambda *a, **k: (1, ""))
    snap = rollout.snapshot("m", "models-inference", NOW - timedelta(minutes=5))
    assert [c["metadata"]["name"] for c in snap.nodeclaims] == ["gpu-large-a"]


def test_a_later_commit_that_contains_the_deploy_is_synced():
    # Four models deployed one after the other: ArgoCD is on the last push,
    # which contains the first one's commit.
    later = rollout.Snapshot(app=_app(revision="ffff999"), synced=True, pods=[_pod()])
    assert diag(**{k: getattr(later, k) for k in ("app", "synced", "pods")}).stage == "loading the model"
    behind = rollout.Snapshot(app=_app(revision="0000000"), synced=False)
    assert diag(app=behind.app, synced=False).stage == "ArgoCD is syncing the commit"


def test_contains_follows_git_history():
    head = __import__("subprocess").run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    parent = __import__("subprocess").run(["git", "rev-parse", "HEAD~1"], capture_output=True, text=True).stdout.strip()
    assert rollout.contains(head, parent) and not rollout.contains(parent, head)


class TestARedeploy:
    """Ergo redeployed without its draft (ai-platform-bench, 2026-12-08): the
    old pod was still ready right after the push and was asked first."""

    def test_the_pods_from_before_the_push_are_not_the_deploys(self):
        snap = rollout.Snapshot(pods=[_pod("old", ready=True), _pod("new")])
        assert [p["metadata"]["name"] for p in rollout.current_pods(snap, {"old"}, 10).pods] == ["new"]

    def test_while_no_new_pod_has_come_there_is_none(self):
        snap = rollout.Snapshot(pods=[_pod("old", ready=True)])
        assert rollout.current_pods(snap, {"old"}, 10).pods == []
        # A change that makes no new pods: after the grace, the running ones count.
        assert [p["metadata"]["name"] for p in rollout.current_pods(snap, {"old"}, rollout.ROLLOUT_GRACE_S).pods] \
            == ["old"]

    def test_a_terminating_pod_never_counts(self):
        gone = _pod("old", ready=True)
        gone["metadata"]["deletionTimestamp"] = NOW.isoformat()
        assert rollout.current_pods(rollout.Snapshot(pods=[gone]), set(), 999).pods == []

    def test_follow_waits_for_the_new_pod(self, capsys):
        old, new = _pod("old", ready=True), _pod("new", ready=True)
        snaps = iter([rollout.Snapshot(app=_app(), pods=[old]), rollout.Snapshot(app=_app(), pods=[old]),
                      rollout.Snapshot(app=_app(), pods=[old, _pod("new")]), rollout.Snapshot(app=_app(), pods=[new])])
        asked = []
        t = [0.0]
        code = rollout.follow("m", "models-inference", sha="abc1234def", expected_s=60, replacing=True, C=C,
                              clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s),
                              take=lambda *_: next(snaps), ask=lambda pod: asked.append(pod) or (True, "ok"))
        assert code == rollout.ANSWERED and asked == ["new"]
