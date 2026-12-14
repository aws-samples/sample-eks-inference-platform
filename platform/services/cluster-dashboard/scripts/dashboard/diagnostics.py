"""Kubernetes events, GPU capacity warnings and the deploy diagnostics of a
model that is starting or failing (pod phase, events, log tail)."""
from __future__ import annotations

from collections.abc import Callable

from dashboard.endpoints import SETTLED, model_status
from dashboard.pods import deploy_pod
from pha.loading import epoch


# Karpenter warning reasons that explain a GPU deploy stuck on capacity.
PROVISION_HINTS = ("capacity", "fulfill", "launch", "zonal", "quota")


def event_record(e: dict) -> dict:
    io = e.get("involvedObject", {}) or {}
    return {
        "type": e.get("type", ""), "reason": e.get("reason", ""),
        "message": " ".join((e.get("message", "") or "").split())[:220],
        "count": int(e.get("count", 1) or 1), "obj": io.get("name", ""),
        "ts": e.get("lastTimestamp") or e.get("eventTime") or "",
        "by": (e.get("source", {}) or {}).get("component", "") or e.get("reportingComponent", ""),
    }


def events_of_kind(items: list[dict], kind: str) -> list[dict]:
    return [event_record(e) for e in items if (e.get("involvedObject", {}) or {}).get("kind") == kind]


def claim_pool(claim_name: str, claims: dict[str, dict]) -> str:
    """The NodePool of a NodeClaim: its record's, else its name without the
    random suffix (Karpenter names claims <pool>-<suffix>; a claim that failed
    to launch is often deleted before its event is read)."""
    rec = claims.get(claim_name)
    return rec["pool"] if rec and rec.get("pool") else claim_name.rsplit("-", 1)[0]


def active_provisioning(nodeclaim_events: list[dict], nodeclaims: list[dict]) -> list[dict]:
    """The events not cleared by a later launch: an event (capacity error,
    ...) is dropped once a NodeClaim of the same pool created after it has
    launched, since Karpenter has then found capacity."""
    claims = {c["name"]: c for c in nodeclaims}
    launched: dict[str, float] = {}
    for c in nodeclaims:
        created = epoch(c.get("created"))
        if c.get("launched") and created is not None:
            launched[c["pool"]] = max(launched.get(c["pool"], 0.0), created)
    out = []
    for e in nodeclaim_events:
        at = epoch(e.get("ts"))
        newest = launched.get(claim_pool(e.get("obj", ""), claims))
        if at is None or newest is None or at > newest:
            out.append(e)
    return out


def provisioning_warnings(nodeclaim_events: list[dict]) -> list[dict]:
    """Up to 5 distinct Karpenter capacity warnings (GPU provisioning)."""
    out, seen = [], set()
    for e in nodeclaim_events:
        if e["type"] != "Warning" or not any(h in e["reason"].lower() for h in PROVISION_HINTS):
            continue
        key = (e["reason"], e["message"][:60])
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out[:5]


def log_container(pod_status: dict | None) -> str:
    """The container whose log tail the diagnostics show: the pod's first
    one, while the pod is Running with no container ready (the model is
    loading). "" when no log is shown."""
    st = pod_status or {}
    cstats = st.get("containerStatuses", []) or []
    if st.get("phase") != "Running" or not cstats or any(c.get("ready") for c in cstats):
        return ""
    return cstats[0].get("name") or ""


def log_tail_targets(endpoints: list[dict], pods: list[dict],
                     pod_status: Callable[[str], dict | None]) -> list[tuple[str, str]]:
    """(pod, container) of every log tail deploy_diagnostics shows: for each
    endpoint that is not running, its displayed pod while the model loads."""
    out = []
    for ep in endpoints:
        pod = deploy_pod(ep["name"], pods) if model_status(ep) not in SETTLED else None
        container = log_container(pod_status(pod["name"])) if pod else ""
        if container:
            out.append((pod["name"], container))
    return out


def deploy_diagnostics(models: list[dict], pods: list[dict], pod_events: list[dict],
                       provisioning: list[dict], pod_status: Callable[[str], dict | None],
                       log_tail: Callable[[str, str], str], muted_pods: frozenset | set = frozenset()) -> None:
    """Attach a `deploy` block to every self-hosted model that is starting or
    failing (not running, not scaled to zero): its pod's phase and waiting
    reason, the most useful recent events, GPU capacity warnings when the pod
    is unschedulable, and a log tail while the model loads. `pod_status(name)`
    returns the pod's `status` object; `log_tail(pod, container)` returns
    recent log text. Readiness-probe failures (Unhealthy) of a pod that is
    still loading (`muted_pods`) are expected: they are marked `muted` and
    listed after the others."""
    ev_index: dict = {}
    for e in pod_events:
        ev_index.setdefault(e["obj"], []).append(e)
    for m in models:
        if m.get("status") in SETTLED or m.get("tier") == "bedrock":
            continue
        pod = deploy_pod(m["name"], pods)
        dep = {"phase": "NoPod", "pod": "", "waiting": None, "events": [], "provisioning": [], "log": []}
        if pod:
            dep["pod"], dep["phase"] = pod["name"], pod.get("phase", "")
            evs = ev_index.get(pod["name"], [])
            unschedulable = any(e["reason"] == "FailedScheduling" for e in evs)
            # Most useful few: warnings first, newest first, one per reason.
            # (The pre-rebuild sort put Normal events first, contrary to its
            # own comment; fixed here.)
            picked, reasons = [], set()
            muted = pod["name"] in muted_pods
            for e in sorted(evs, key=lambda e: (not (muted and e["reason"] == "Unhealthy"), e["type"] == "Warning",
                                                e["ts"]), reverse=True):
                if e["reason"] in reasons:
                    continue
                reasons.add(e["reason"])
                picked.append(dict(e, muted=muted and e["reason"] == "Unhealthy"))
                if len(picked) >= 4:
                    break
            dep["events"] = picked
            if pod.get("phase") == "Pending" and unschedulable and (pod.get("gpu", 0) or 0) > 0 and provisioning:
                dep["provisioning"] = provisioning
            st = pod_status(pod["name"])
            if st:
                for c in st.get("containerStatuses", []) or []:
                    w = (c.get("state", {}) or {}).get("waiting")
                    if w and not dep["waiting"]:
                        dep["waiting"] = {"reason": w.get("reason", ""),
                                          "message": " ".join((w.get("message", "") or "").split())[:200]}
                cname = log_container(st)
                if cname:
                    txt = log_tail(pod["name"], cname)
                    if txt:
                        dep["log"] = [ln for ln in txt.splitlines() if ln.strip()][-14:]
        m["deploy"] = dep
