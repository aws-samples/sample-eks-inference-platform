"""Follow a deployed model to its first answer, and say why it is stuck.

After `--deploy` pushes the manifest, a model goes through ArgoCD (sync to the
pushed commit), kro (the endpoint's pods), Karpenter (a GPU node), the image
pull, the weights and the engine start, which takes from minutes to over half
an hour. Each step can fail quietly: a pod Pending on a vCPU quota, an image
that cannot be pulled, an engine that runs out of memory and restarts. new-model
watches those steps (read-only kubectl), prints each one as it is reached, and
stops at the first answer to a test request, or with the cause and the fix.

`diagnose` is the decision on one snapshot of the cluster (pure, tested);
`follow` polls and prints. Exit codes: 0 answering (or scaled to zero by
design), 3 stuck with a cause, 4 still starting at the time limit.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import functools
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

NAMESPACE = "inference"
ARGOCD_NAMESPACE = "argocd"
POLL_S = 10
MIN_TIMEOUT_S = 15 * 60
# A pod Pending this long with Karpenter's reason and no node launching is stuck.
UNSCHEDULABLE_PATIENCE_S = 5 * 60
# A redeploy whose change makes no new pods: after this long its running pods are the deploy's.
ROLLOUT_GRACE_S = 3 * 60
ANSWERED, STUCK, TIMED_OUT = 0, 3, 4
# Each line as it happens, also when the output goes to a file or a pipe.
print = functools.partial(print, flush=True)  # noqa: A001

# vCPU quota and capacity errors in a NodeClaim's Launched condition (EC2 RunInstances / CreateFleet codes).
QUOTA_ERRORS = ("VcpuLimitExceeded", "MaxSpotInstanceCountExceeded", "InstanceLimitExceeded")
CAPACITY_ERRORS = ("InsufficientInstanceCapacity", "InsufficientCapacity", "UnfulfillableCapacity")
IMAGE_ERRORS = ("ErrImagePull", "ImagePullBackOff", "InvalidImageName")

# Run inside the serving container: the model id vLLM serves, then a short
# completion. The container has python3 (the vLLM images do) and the server
# listens on localhost:8000 on every serving kind.
PROBE = """
import json, time, urllib.request
base = "http://127.0.0.1:8000/v1"
model = json.load(urllib.request.urlopen(base + "/models", timeout=20))["data"][0]["id"]
body = json.dumps({"model": model, "prompt": "Hello", "max_tokens": 8, "temperature": 0}).encode()
req = urllib.request.Request(base + "/completions", data=body, headers={"Content-Type": "application/json"})
t = time.time()
out = json.load(urllib.request.urlopen(req, timeout=120))
print(json.dumps({"model": model, "text": out["choices"][0]["text"], "seconds": round(time.time() - t, 2)}))
"""


@dataclass(frozen=True)
class Snapshot:
    """What the cluster says about one model at one moment."""
    app: dict | None = None                    # the ArgoCD Application (None: not readable)
    synced: bool | None = None                 # its revision contains the pushed commit (None: not checked)
    pods: list[dict] = field(default_factory=list)
    nodeclaims: list[dict] = field(default_factory=list)   # created since the deploy
    events: dict[str, str] = field(default_factory=dict)   # pod -> its latest Warning event
    logs: dict[str, str] = field(default_factory=dict)     # pod -> the previous container's last lines


@dataclass(frozen=True)
class Status:
    stage: str              # a few words: what it is doing or waiting for
    detail: str = ""
    ready_pod: str = ""     # a pod to send the test request to, once every pod is ready
    stuck: bool = False     # it will not get further without a change
    fix: str = ""


def _ts(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _age_s(obj: dict, now: datetime) -> float:
    t = _ts((obj.get("metadata") or {}).get("creationTimestamp", ""))
    return (now - t).total_seconds() if t else 0.0


def _condition(obj: dict, kind: str) -> dict:
    return next((c for c in (obj.get("status") or {}).get("conditions") or [] if c.get("type") == kind), {})


def _instance_type(claim: dict) -> str:
    """The claim's instance type: its label once launched, else its candidates."""
    labels = (claim.get("metadata") or {}).get("labels") or {}
    if labels.get("node.kubernetes.io/instance-type"):
        return labels["node.kubernetes.io/instance-type"]
    values = next((r.get("values") or [] for r in (claim.get("spec") or {}).get("requirements") or []
                   if r.get("key") == "node.kubernetes.io/instance-type"), [])
    return values[0] if len(values) == 1 else (f"one of {len(values)} GPU types" if values else "a GPU node")


def _serving_pod(pods: list[dict]) -> dict:
    """The pod that answers: an llm-d decode pod, a multi-node group's leader, else the first."""
    def rank(p):
        labels = (p.get("metadata") or {}).get("labels") or {}
        return (labels.get("llm-d.ai/role") not in (None, "decode"),
                labels.get("leaderworkerset.sigs.k8s.io/worker-index", "0") != "0")
    return sorted(pods, key=rank)[0]


def diagnose(snap: Snapshot, *, sha: str | None, now: datetime, scale_to_zero: bool = False) -> Status:
    """Where the model is on its way to an answer, from one snapshot."""
    app = snap.app
    if app is not None and sha:
        status = app.get("status") or {}
        op = status.get("operationState") or {}
        if op.get("phase") in ("Failed", "Error"):
            return Status("ArgoCD sync failed", op.get("message", ""), stuck=True,
                          fix=f"kubectl describe application -n {ARGOCD_NAMESPACE} {app['metadata']['name']}")
        revision = str((status.get("sync") or {}).get("revision") or "")
        synced = snap.synced if snap.synced is not None else revision.startswith(sha[:7])
        if not synced:
            return Status("ArgoCD is syncing the commit", sha[:7])
    if not snap.pods:
        if scale_to_zero:
            return Status("scaled to zero", "no pod runs until the first request; send one through LiteLLM "
                          "to start it")
        return Status("waiting for its pods", "kro creates them from the endpoint")
    for pod in snap.pods:
        name = pod["metadata"]["name"]
        for cs in (pod.get("status") or {}).get("containerStatuses") or []:
            waiting = (cs.get("state") or {}).get("waiting") or {}
            last = (cs.get("lastState") or {}).get("terminated") or {}
            if waiting.get("reason") in IMAGE_ERRORS:
                return Status("the image cannot be pulled", waiting.get("message", ""), stuck=True,
                              fix="check the image name and that the node can reach its registry "
                                  "(--vllm-image, or the recipe's image)")
            if last.get("reason") == "OOMKilled":
                limit = next((c.get("resources", {}).get("limits", {}).get("memory", "")
                              for c in pod["spec"]["containers"] if c.get("name") == cs.get("name")), "")
                return Status("the engine ran out of host memory (OOMKilled)", f"container {cs.get('name')}, "
                              f"limit {limit or '?'}", stuck=True,
                              fix="deploy again with a larger --worker-memory (e.g. twice the limit)")
            if waiting.get("reason") == "CrashLoopBackOff" or (last and cs.get("restartCount", 0) >= 1
                                                                 and not cs.get("ready")):
                return Status("the engine stops while starting", snap.logs.get(name, "")
                              or f"exit code {last.get('exitCode', '?')}", stuck=True,
                              fix=f"kubectl logs -n {NAMESPACE} {name} -c {cs.get('name')} --previous")
        if _condition(pod, "PodScheduled").get("status") == "False":
            return _pending(pod, snap, now)
    if all(_condition(p, "Ready").get("status") == "True" for p in snap.pods):
        return Status("ready", ready_pod=_serving_pod(snap.pods)["metadata"]["name"])
    running = sum(_condition(p, "Ready").get("status") == "True" for p in snap.pods)
    return Status("loading the model", f"{running} of {len(snap.pods)} pods ready (weights, then the engine)")


def _pending(pod: dict, snap: Snapshot, now: datetime) -> Status:
    """A pod no node can take yet: the NodeClaims Karpenter made for it, or its scheduling events."""
    for claim in snap.nodeclaims:
        launched = _condition(claim, "Launched")
        message = f"{launched.get('reason', '')} {launched.get('message', '')}".strip()
        itype = _instance_type(claim)
        if launched.get("status") == "False" and any(e in message for e in QUOTA_ERRORS):
            return Status(f"the account's EC2 vCPU quota cannot launch {itype}", message, stuck=True,
                          fix="request a quota increase (new-model prints the command when it sizes the model), "
                              "or pick a smaller type with --instance-type")
        if launched.get("status") == "False" and any(e in message for e in CAPACITY_ERRORS):
            return Status(f"EC2 has no {itype} capacity in the cluster's zones now", "Karpenter keeps trying",
                          fix=f"wait, or reserve it: ./platformctl capacity {itype}")
    if snap.nodeclaims:
        return Status("waiting for a GPU node", f"Karpenter is launching {_instance_type(snap.nodeclaims[-1])}")
    event = snap.events.get(pod["metadata"]["name"], "")
    if any(e in event for e in CAPACITY_ERRORS):     # between a failed claim and Karpenter's next one
        return Status("EC2 has no GPU capacity in the cluster's zones now", "Karpenter keeps trying",
                      fix="wait, or reserve it: ./platformctl capacity <instance-type>")
    if event and _age_s(pod, now) > UNSCHEDULABLE_PATIENCE_S:
        return Status("no node can run the pod", event, stuck=True,
                      fix="kubectl get nodepools; the GPU NodePools' limits or instance requirements may exclude it")
    return Status("waiting for a GPU node", event or "Karpenter is choosing an instance")


# --------------------------------------------------------------------------- #
# The cluster                                                                 #
# --------------------------------------------------------------------------- #

def _kubectl(*args: str, timeout: int = 30) -> tuple[int, str]:
    try:
        r = subprocess.run(["kubectl", *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)
    return r.returncode, r.stdout if r.returncode == 0 else r.stderr


def _items(*args: str) -> list[dict]:
    rc, out = _kubectl("get", *args, "-o", "json")
    if rc != 0:
        return []
    try:
        return json.loads(out).get("items") or []
    except ValueError:
        return []


def contains(revision: str, sha: str) -> bool:
    """Whether ArgoCD's `revision` includes the pushed commit: it is that
    commit, or a later one (another deploy pushed after it)."""
    if not revision or revision.startswith(sha[:7]):
        return bool(revision)
    here = os.path.dirname(os.path.abspath(__file__))
    for attempt in (0, 1):
        r = subprocess.run(["git", "-C", here, "merge-base", "--is-ancestor", sha, revision],
                           capture_output=True, text=True)
        if r.returncode in (0, 1):
            return r.returncode == 0
        if attempt == 0:      # a revision pushed from elsewhere: fetch it once
            subprocess.run(["git", "-C", here, "fetch", "-q", "origin"], capture_output=True, text=True)
    return False


def snapshot(name: str, app: str, since: datetime, sha: str | None = None) -> Snapshot:
    pods = _items("pods", "-n", NAMESPACE, "-l", f"app.kubernetes.io/name={name}")
    rc, out = _kubectl("get", "application", app, "-n", ARGOCD_NAMESPACE, "-o", "json")
    try:
        app_doc = json.loads(out) if rc == 0 else None
    except ValueError:
        app_doc = None
    pending = [p for p in pods if _condition(p, "PodScheduled").get("status") == "False"]
    claims, events, logs = [], {}, {}
    if pending:
        all_claims = _items("nodeclaims")
        nominated: set[str] = set()
        for p in pending:
            pname = p["metadata"]["name"]
            evs = _items("events", "-n", NAMESPACE, "--field-selector", f"involvedObject.name={pname}")
            warn = [e for e in evs if e.get("type") == "Warning"]
            if warn:
                events[pname] = str(warn[-1].get("message", ""))[:300]
            # Karpenter names the claim it made for the pod: "Pod should schedule on: nodeclaim/<name>".
            nominated |= {str(e.get("message", "")).rsplit("nodeclaim/", 1)[-1].strip()
                          for e in evs if e.get("reason") == "Nominated" and "nodeclaim/" in str(e.get("message", ""))}
        claims = [c for c in all_claims
                  if (c.get("metadata") or {}).get("name") in nominated
                  or (not nominated and (_ts((c.get("metadata") or {}).get("creationTimestamp", "")) or since) >= since)]
        claims = [c for c in claims if _condition(c, "Initialized").get("status") != "True"]
    for p in pods:
        for cs in (p.get("status") or {}).get("containerStatuses") or []:
            if cs.get("restartCount", 0) >= 1 and not cs.get("ready"):
                rc, out = _kubectl("logs", "-n", NAMESPACE, p["metadata"]["name"], "-c", cs["name"],
                                   "--previous", "--tail", "40")
                errors = [ln.strip() for ln in out.splitlines() if "Error" in ln or "error" in ln][-3:]
                logs[p["metadata"]["name"]] = " | ".join(errors)[-500:]
    revision = str((((app_doc or {}).get("status") or {}).get("sync") or {}).get("revision") or "")
    synced = contains(revision, sha) if app_doc is not None and sha else None
    return Snapshot(app=app_doc, synced=synced, pods=pods, nodeclaims=claims, events=events, logs=logs)


def probe(pod: dict | str) -> tuple[bool, str]:
    """(answered, what it said or why not): a short completion from inside the serving container."""
    name = pod if isinstance(pod, str) else pod["metadata"]["name"]
    pods = _items("pods", "-n", NAMESPACE, "--field-selector", f"metadata.name={name}")
    containers = (pods[0]["spec"]["containers"] if pods else [])
    serving = next((c["name"] for c in containers if (c.get("command") or [])[:2] == ["vllm", "serve"]),
                   containers[0]["name"] if containers else "")
    rc, out = _kubectl("exec", "-n", NAMESPACE, name, "-c", serving, "--", "python3", "-c", PROBE, timeout=150)
    if rc != 0:
        return False, out.strip().splitlines()[-1] if out.strip() else "no answer"
    try:
        answer = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return False, out.strip()[-200:]
    return True, f"{answer['model']} answered {answer['text'].strip()[:60]!r} in {answer['seconds']} s"


def current_pods(snap: Snapshot, before: set[str], elapsed: float) -> Snapshot:
    """The snapshot with the pods of this deploy only. A terminating pod never;
    on a redeploy, the pods that ran before the push only once no new pod has
    come for ROLLOUT_GRACE_S (the change needed none). Otherwise a pod of the
    old version, still ready, would answer for the new one (ai-platform-bench,
    2026-12-08: Ergo redeployed without its draft)."""
    from dataclasses import replace
    pods = [p for p in snap.pods if not (p.get("metadata") or {}).get("deletionTimestamp")]
    new = [p for p in pods if p["metadata"]["name"] not in before]
    if new or not before:
        return replace(snap, pods=new)
    return replace(snap, pods=pods if elapsed >= ROLLOUT_GRACE_S else [])


def follow(name: str, app: str, *, sha: str | None, expected_s: int, scale_to_zero: bool = False,
           replacing: bool = False, C: type, clock=time.monotonic, sleep=time.sleep, take=snapshot,
           ask=probe) -> int:
    """Poll until the model answers, is stuck, or the time limit passes.
    `replacing`: the push changed a manifest that was deployed already."""
    if shutil.which("kubectl") is None and take is snapshot:
        print(f"{C.YELLOW}kubectl not found: not following the rollout.{C.RESET}")
        return TIMED_OUT
    limit = max(MIN_TIMEOUT_S, 2 * expected_s)
    started, since = clock(), datetime.now(timezone.utc)
    expected = f"expected ~{max(1, round(expected_s / 60))} min; " if expected_s else ""
    since_what = "after the push" if sha else "of following"
    print(f"\n{C.BOLD}Following {name}{C.RESET} {C.DIM}({expected}Ctrl-C stops following, not the deploy){C.RESET}")
    last, before = None, None
    try:
        while True:
            elapsed = clock() - started
            snap = take(name, app, since, sha)
            if before is None:
                before = {p["metadata"]["name"] for p in snap.pods} if replacing else set()
            status = diagnose(current_pods(snap, before, elapsed), sha=sha, now=datetime.now(timezone.utc),
                              scale_to_zero=scale_to_zero)
            stamp = f"[{int(elapsed) // 60:02d}:{int(elapsed) % 60:02d}]"
            if (status.stage, status.detail) != last:
                print(f"  {C.DIM}{stamp}{C.RESET} {status.stage}" + (f": {status.detail}" if status.detail else ""))
                last = (status.stage, status.detail)
            if status.stuck:
                print(f"  {C.RED}✗ stuck:{C.RESET} {status.stage}.\n    Fix: {status.fix}\n"
                      f"    {C.DIM}The manifest is deployed; after the fix deploy again, or remove it: "
                      f"./platformctl new-model --undeploy {name}{C.RESET}")
                return STUCK
            if status.stage == "scaled to zero":
                return ANSWERED
            if status.ready_pod:
                ok, said = ask(status.ready_pod)
                if ok:
                    print(f"  {C.GREEN}✓{C.RESET} {said} {C.DIM}({int(elapsed) // 60} min {since_what}){C.RESET}")
                    return ANSWERED
                last = ("probe", said)
                print(f"  {C.DIM}{stamp}{C.RESET} ready, but no answer yet: {said}")
            if elapsed > limit:
                print(f"  {C.YELLOW}still {status.stage} after {int(elapsed) // 60} min.{C.RESET} "
                      f"Follow on: ./platformctl new-model --status {name}")
                return TIMED_OUT
            sleep(POLL_S)
    except KeyboardInterrupt:
        print(f"\n  {C.DIM}stopped following; the deploy goes on. Follow on: "
              f"./platformctl new-model --status {name}{C.RESET}")
        return TIMED_OUT
