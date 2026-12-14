"""The activity feed: the Kubernetes events that matter (warnings, and the
normal steps of a model start and of a node's life) and the transitions the
backend sees between derive passes (a model loading -> serving, a node
ready -> NotReady, an Argo CD app Healthy -> Degraded, a NodeClaim launched).
Kept in memory: newest first, the last KEEP_SEC, at most MAX_ITEMS.

item: {ts, kind (model-state | node | argo | k8s-event), obj, model, message, level (info | warn)}
"""
from __future__ import annotations

from collections.abc import Hashable

from dashboard.classify_common import fmt_duration
from pha.loading import epoch

MAX_ITEMS = 200
KEEP_SEC = 86400
# Normal events worth a line: a pod's start, its end, and Karpenter's node steps.
NORMAL_REASONS = frozenset({"Scheduled", "Pulled", "Started", "Killing", "Created", "Launched", "Registered",
                            "Initialized", "Nominated", "DisruptionTerminating", "Evicted", "TriggeredScaleUp",
                            "SuccessfulRescale"})
CLAIM_STAGES = ("launched", "registered", "initialized")
CLUSTER_KINDS = frozenset({"Node", "NodeClaim", "NodePool"})     # obj "<kind>/<name>"


def _item(ts: float, kind: str, obj: str, model: str | None, message: str, level: str = "info") -> dict:
    return {"ts": ts, "kind": kind, "obj": obj, "model": model, "message": message, "level": level}


def event_item(e: dict, model: str | None) -> dict | None:
    """The feed line of a projected Kubernetes event, None for one left out."""
    if e.get("type") != "Warning" and e.get("reason") not in NORMAL_REASONS:
        return None
    io = e.get("involvedObject") or {}
    at = epoch(e.get("lastTimestamp") or e.get("eventTime") or (e.get("metadata") or {}).get("creationTimestamp"))
    if at is None:
        return None
    kind, name = io.get("kind", ""), io.get("name", "")
    namespace = io.get("namespace") or (e.get("metadata") or {}).get("namespace")
    obj = f"{kind.lower()}/{name}" if kind in CLUSTER_KINDS or not namespace else f"{namespace}/{name}"
    message = " ".join(f"{e.get('reason', '')}: {e.get('message', '')}".split())[:300]
    return _item(at, "k8s-event", obj, model, message, "warn" if e.get("type") == "Warning" else "info")


class Activity:
    """Feed items plus what the last pass saw, to tell transitions."""

    def __init__(self):
        self._items: dict[Hashable, dict] = {}
        self._seq = 0
        self._seen: dict[str, dict] | None = None     # None until the first pass

    def add(self, item: dict, key: Hashable | None = None) -> None:
        """Add an item; one with the same `key` (an event) is replaced."""
        if key is None:
            self._seq += 1
            key = ("transition", self._seq)
        self._items[key] = item

    def items(self, now: float) -> list[dict]:
        """Newest first, within KEEP_SEC of `now`, at most MAX_ITEMS (older ones are dropped)."""
        kept = sorted(((k, v) for k, v in self._items.items() if now - v["ts"] <= KEEP_SEC),
                      key=lambda kv: kv[1]["ts"], reverse=True)[:MAX_ITEMS]
        self._items = dict(kept)
        return [dict(v) for _k, v in kept]

    def observe(self, now: float, models: list[dict], nodes: list[dict], argocd: list[dict],
                claims: list[dict], synced: bool = True) -> None:
        """Record what changed since the last pass (nothing on the first).
        A pass made before the Kubernetes lists have loaded (`synced` False)
        sees an empty cluster: it is not kept as the baseline, or the next pass
        would report everything that already exists as new."""
        if not synced:
            return
        seen = {"model": {m["name"]: m for m in models}, "node": {n["name"]: n for n in nodes},
                "argo": {a["name"]: a for a in argocd}, "claim": {c["name"]: c for c in claims}}
        if self._seen is not None:
            for item in (_model_changes(now, self._seen["model"], seen["model"])
                         + _node_changes(now, self._seen["node"], seen["node"])
                         + _argo_changes(now, self._seen["argo"], seen["argo"])
                         + _claim_changes(now, self._seen["claim"], seen["claim"])):
                self.add(item)
        self._seen = seen


def _model_changes(now: float, before: dict, after: dict) -> list[dict]:
    out = []
    for name, m in after.items():
        old = (before.get(name) or {}).get("state", "created")
        if old == m.get("state"):
            continue
        load = m.get("lastLoad") or {}
        took = f" (load took {fmt_duration(load['seconds'])})" if m.get("state") == "serving" and load else ""
        level = "warn" if m.get("state") in ("failed", "degraded") else "info"
        out.append(_item(now, "model-state", f"inference/{name}", name, f"{name}: {old} → {m.get('state')}{took}",
                         level))
    out += [_item(now, "model-state", f"inference/{n}", n, f"{n}: removed") for n in before if n not in after]
    return out


def _ready_word(node: dict) -> str:
    return "ready" if node.get("ready") else "NotReady"


def _node_changes(now: float, before: dict, after: dict) -> list[dict]:
    out = []
    for name, n in after.items():
        short, old = name.split(".")[0], before.get(name)
        if old is None:
            out.append(_item(now, "node", f"node/{name}", None, f"{short}: joined ({n.get('instance')})"))
        elif bool(old.get("ready")) != bool(n.get("ready")):
            out.append(_item(now, "node", f"node/{name}", None, f"{short}: {_ready_word(old)} → {_ready_word(n)}",
                             "info" if n.get("ready") else "warn"))
    out += [_item(now, "node", f"node/{n}", None, f"{n.split('.')[0]}: removed") for n in before if n not in after]
    return out


def _argo_changes(now: float, before: dict, after: dict) -> list[dict]:
    out = []
    for name, a in after.items():
        old = before.get(name)
        for field in ("health", "sync"):
            if old is not None and old.get(field) != a.get(field):
                level = "warn" if a.get(field) in ("Degraded", "Missing") else "info"
                out.append(_item(now, "argo", f"argocd/{name}", None, f"{name}: {old.get(field)} → {a.get(field)}",
                                 level))
    return out


def _claim_changes(now: float, before: dict, after: dict) -> list[dict]:
    out = []
    for name, c in after.items():
        old = before.get(name) or {}
        steps = [s for s in CLAIM_STAGES if c.get(s) and not old.get(s)]
        if steps or name not in before:
            what = ", ".join(steps) if steps else "created"
            out.append(_item(now, "node", f"nodeclaim/{name}", None,
                             f"NodeClaim {name} ({c.get('instance') or c.get('pool')}): {what}"))
    out += [_item(now, "node", f"nodeclaim/{n}", None, f"NodeClaim {n}: deleted") for n in before if n not in after]
    return out
