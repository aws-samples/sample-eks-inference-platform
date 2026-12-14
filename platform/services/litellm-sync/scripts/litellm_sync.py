#!/usr/bin/env python3
"""litellm-sync — the single owner of LiteLLM's model registry.

Watches the serving-tier custom resources and BedrockModels and keeps LiteLLM's
model list in sync with them, so the LiteLLM master key is needed in one place
only:

  Serving tiers (kro.run/v1alpha1):
    - vllmendpoints        -> api_base http://<name>-vllm.<ns>.svc.cluster.local:8000/v1
    - llmdendpoints        -> api_base http://<name>-epp.<ns>.svc.cluster.local:80/v1
    - llmddisaggendpoints  -> api_base http://<name>-epp.<ns>.svc.cluster.local:80/v1

  Bedrock models (bedrock.ai-platform/v1alpha1):
    - bedrockmodels        -> native LiteLLM bedrock/ upstream (no api_base;
                              auth = the litellm pod's IRSA role)

Which resources are registered. Only those in REGISTER_NAMESPACES (default:
`inference`, the one namespace models are served from). A resource anywhere
else is watched, so that a finalizer it still carries can be removed and a
Warning Event can say why it is ignored, but it is never registered and it
never changes or removes an entry.

Whose entry is whose (sync_policy.py). LiteLLM's registry is shared and a model
is called by its name, so an entry is tied to its resource by its id instead:
the id is made from the resource's namespace, kind and name, and it is the
primary key of LiteLLM's model table. The controller adds, replaces and deletes
only the entry with the resource's own id. A resource that asks for a name
another resource holds is refused (Warning Event `NameTaken`); a free name goes
to the oldest resource that asks for it. Entries made by earlier versions (an id
LiteLLM chose) are taken over by their resource: the owned entry is added first,
then the old one is removed, so the model answers throughout.

Lifecycle (finalizer-driven, self-healing):

  1. LIST every kind once, so the resources are known before the first decision.
  2. WATCH each kind. Live resource -> add our finalizer, then make LiteLLM hold
     exactly one entry for it with the resource's current settings.
  3. Resource WITH deletionTimestamp -> remove its entry, then remove our
     finalizer so deletion can complete.
  4. RECONCILE every RECONCILE_INTERVAL_SEC (and right after an entry was
     removed) -> repeat 2 and 3 for every resource, then sweep: an entry no live
     resource stands behind is removed, but only when every kind could be listed
     and the entry is still without a resource SWEEP_GRACE_SEC later. A kind
     that fails to list therefore never costs its models their entries.

All registry changes are serialized under REGISTRY_LOCK. Only DB-registered
models are ever touched (model_info.db_model == True); a static model of
litellm.yaml is excluded outright.

Single replica, no state of its own: what it knows is rebuilt from Kubernetes
and LiteLLM on every start. All config is via env vars (see deployment.yaml).
"""

from __future__ import annotations

import json
import logging
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request

from kubernetes import client, config, watch  # type: ignore[import-untyped]
from kubernetes.client.exceptions import ApiException  # type: ignore[import-untyped]

from sync_params import (  # noqa: F401 - re-exported: tests and readers find them here
    BEDROCK_KINDS,
    COLD_START_ANSWER_SEC,
    CR_VERSION,
    KIND_GROUP,
    KIND_NAME,
    KINDS,
    SERVING_GROUP,
    SERVING_KINDS,
    _litellm_params_for,
    _model_alias,
    _params_drifted,
    _spec,
)
from sync_policy import (  # noqa: F401 - re-exported, as above
    BEDROCK_ENDPOINT_PATTERN,
    Claim,
    Registration,
    bedrock_endpoint_allowed,
    bedrock_spec_problem,
    is_owned_id,
    owned_id,
    parse_namespaces,
    plan_registration,
    plan_removal,
    plan_sweep,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("litellm-sync")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

LITELLM_BASE_URL = os.environ.get(
    "LITELLM_BASE_URL", "http://litellm.ai-platform.svc.cluster.local:4000"
).rstrip("/")
LITELLM_MASTER_KEY = os.environ.get("LITELLM_MASTER_KEY", "")
FINALIZER = os.environ.get("FINALIZER", "litellm.ai-platform/deregister")
RECONCILE_INTERVAL_SEC = int(os.environ.get("RECONCILE_INTERVAL_SEC", "600"))
HTTP_TIMEOUT_SEC = int(os.environ.get("HTTP_TIMEOUT_SEC", "15"))
WATCH_TIMEOUT_SEC = int(os.environ.get("WATCH_TIMEOUT_SEC", "300"))
# Limit for one Kubernetes list, patch or Event call. They run while the
# registry lock is held, so a call that never returned would stop the controller.
K8S_TIMEOUT_SEC = int(os.environ.get("K8S_TIMEOUT_SEC", "30"))

# The LiteLLM Deployment litellm-sync restarts after removing the last DB model
# (see _restart_litellm). RBAC: a Role in its namespace, defined with LiteLLM.
LITELLM_NAMESPACE = os.environ.get("LITELLM_NAMESPACE", "ai-platform")
LITELLM_DEPLOYMENT = os.environ.get("LITELLM_DEPLOYMENT", "litellm")
RESTART_ANNOTATION = "litellm.ai-platform/restarted-at"

# Namespaces whose resources are registered (comma separated).
REGISTER_NAMESPACES = parse_namespaces(os.environ.get("REGISTER_NAMESPACES", ""))
# How long an entry must have been without a resource before the sweep removes it.
SWEEP_GRACE_SEC = int(os.environ.get("SWEEP_GRACE_SEC", str(RECONCILE_INTERVAL_SEC)))
# A Warning Event for the same resource and reason is repeated at most this often.
WARN_REPEAT_SEC = 3600
# Pause between two reconcile passes that were asked for in a row.
RECONCILE_MIN_GAP_SEC = 5
# Field of an entry's model_info that names its resource, for people reading the
# LiteLLM UI. Decisions use the entry's id only.
OWNER_FIELD = "sync_owner"

stop_event = threading.Event()
# Set to run a reconcile pass now: after an entry was removed, a resource that
# was refused its name may be entitled to it.
_reconcile_now = threading.Event()
# When every CR kind was last listed in one pass (monotonic seconds; None until
# the first complete list at startup). The health probe fails until then, and
# again once it is older than LIST_MAX_AGE_SEC: one failed pass is a hiccup,
# two in a row is a controller that no longer sees its resources.
_all_listed_at: float | None = None
LIST_MAX_AGE_SEC = 2 * RECONCILE_INTERVAL_SEC + 120

# Serializes ALL LiteLLM registry changes and the state below. The watch threads
# (one per kind) and the reconcile thread would otherwise decide on the same
# model at the same time. Re-entrant: a decision reads the state it guards.
REGISTRY_LOCK = threading.RLock()

# State, rebuilt from Kubernetes and LiteLLM after a restart. Each is replaced
# by a new object under REGISTRY_LOCK, never changed in place.
_claims: dict[str, Claim] = {}                      # owner -> live resource that may be registered
_sweep_seen: dict[str, float] = {}                  # entry id -> when it was first seen without a resource
_warned: dict[tuple[str, str, str], float] = {}     # (resource, reason, message) -> when last reported


def _now() -> float:
    return time.monotonic()


def _stop(*_: object) -> None:
    log.info("shutdown requested")
    stop_event.set()
    _reconcile_now.set()


# ---------------------------------------------------------------------------
# LiteLLM client (stdlib urllib — no extra deps beyond the k8s client)
# ---------------------------------------------------------------------------

def _litellm_request(method: str, path: str, body: dict | None = None) -> dict | None:
    """Call the LiteLLM admin API. Returns parsed JSON, or None on transport error.

    Raises nothing — callers treat None as "could not complete, retry later".
    """
    url = f"{LITELLM_BASE_URL}{path}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url=url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {LITELLM_MASTER_KEY}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:  # noqa: S310 (internal cluster URL)
            raw = resp.read().decode()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        log.warning("LiteLLM %s %s -> HTTP %s: %s", method, path, e.code, e.reason)
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        log.warning("LiteLLM %s %s failed: %s", method, path, e)
    return None


def _delete_model_row(model_id: str) -> bool:
    """POST /model/delete for one DB row. Idempotent: a row that is already gone
    counts as deleted.

    LiteLLM runs 2 replicas, and /model/info answered by one replica can still
    list a row another replica (or an earlier pass) has just removed. LiteLLM
    then answers HTTP 400 "Model with id=... not found in db". Treating that as
    a failure kept the finalizer on a deleted CR until a later reconcile, so
    deregistration stalled for minutes (found in testing on LiteLLM
    v1.83.14). Any other error still returns False and is retried.
    """
    url = f"{LITELLM_BASE_URL}/model/delete"
    req = urllib.request.Request(url=url, data=json.dumps({"id": model_id}).encode(), method="POST")
    req.add_header("Authorization", f"Bearer {LITELLM_MASTER_KEY}")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC):  # noqa: S310 (internal cluster URL)
            return True
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode(errors="replace")
        except Exception:  # noqa: BLE001 — the body is best-effort context only
            pass
        if e.code in (400, 404) and "not found" in detail.lower():
            log.info("LiteLLM model row %s already gone — treating delete as done", model_id)
            return True
        log.warning("LiteLLM POST /model/delete -> HTTP %s: %s", e.code, e.reason)
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        log.warning("LiteLLM POST /model/delete failed: %s", e)
    return False


def list_db_model_ids() -> dict[str, list[tuple[str, dict]]] | None:
    """Return {model_name: [(model_id, litellm_params), ...]} for DB-registered
    models only.

    Preserves EVERY DB row for a name (so duplicate registrations are visible and
    can be collapsed) and carries each row's live litellm_params (so register_model
    can detect when a CR's params have drifted from what's registered). Static
    config-file models (db_model == False) are excluded so they can never be
    selected for deletion. Returns None if LiteLLM is unreachable.
    """
    info = _litellm_request("GET", "/model/info")
    if info is None:
        return None
    result: dict[str, list[tuple[str, dict]]] = {}
    for entry in info.get("data", []) or []:
        model_info = entry.get("model_info") or {}
        if not model_info.get("db_model"):
            continue
        name = entry.get("model_name")
        model_id = model_info.get("id")
        params = entry.get("litellm_params") or {}
        if name and model_id:
            result.setdefault(name, []).append((model_id, params))
    return result


def _live_claims() -> tuple[Claim, ...]:
    with REGISTRY_LOCK:
        return tuple(_claims.values())


def _remember(claim: Claim) -> None:
    global _claims
    with REGISTRY_LOCK:
        _claims = {**_claims, claim.owner: claim}


def _forget(owner: str) -> None:
    global _claims
    with REGISTRY_LOCK:
        _claims = {k: v for k, v in _claims.items() if k != owner}


def _replace_kind(plural: str, claims: list[Claim]) -> None:
    """Make `claims` everything that is known of one kind."""
    global _claims
    with REGISTRY_LOCK:
        others = {k: v for k, v in _claims.items() if v.plural != plural}
        _claims = {**others, **{c.owner: c for c in claims}}


def _add_model_row(claim: Claim, litellm_params: dict) -> bool:
    """Add the resource's entry under its own id. The id is the table's primary
    key, so LiteLLM cannot hold two entries for one resource, whatever a stale
    /model/info answer made us believe."""
    resp = _litellm_request("POST", "/model/new", {
        "model_name": claim.alias,
        "litellm_params": litellm_params,
        "model_info": {"id": claim.row_id, OWNER_FIELD: claim.owner},
    })
    return resp is not None


def register_model(claim: Claim, litellm_params: dict) -> Registration | None:
    """Make LiteLLM hold exactly one entry for a live resource, with its current
    settings. Returns what was decided and done, or None when it could not be
    completed (LiteLLM unreachable, a call failed) and must be tried again.

    The decision is plan_registration's: keep, add, replace (the resource's
    settings or alias changed) or refuse (another resource has the name). An
    entry of an earlier version under the same name is removed only after the
    owned entry is in place; if the add fails, the old entry keeps serving.
    """
    with REGISTRY_LOCK:
        db_models = list_db_model_ids()
        if db_models is None:
            return None
        plan = plan_registration(claim, db_models, _live_claims(),
                                 lambda current: _params_drifted(current, litellm_params))
        for model_id in plan.remove_first:
            if not _delete_model_row(model_id):
                return None
        if plan.action == "refuse":
            if plan.remove_first:
                _after_removal(db_models, plan.remove_first, f"{claim.owner} (name taken)")
            return plan
        if plan.action in ("add", "replace"):
            if not _add_model_row(claim, litellm_params):
                return None
            log.info("%s model %s for %s (%s)", "registered" if plan.action == "add" else "re-registered",
                     claim.alias, claim.owner, litellm_params.get("model"))
        for model_id in plan.remove_after:
            _delete_model_row(model_id)
        if plan.remove_after:
            log.info("model %s: removed %d entr%s of an earlier version", claim.alias,
                     len(plan.remove_after), "y" if len(plan.remove_after) == 1 else "ies")
        return plan


def _restart_litellm(reason: str) -> bool:
    """Rolling-restart the LiteLLM Deployment (2 replicas + PDB: no downtime).

    Works around a LiteLLM bug (present in v1.81.9 and every v1.83.14-stable
    patch; fixed on LiteLLM main): each replica's periodic DB sync skips
    removals when the DB holds zero models (`_delete_deployment` returns early
    on `len(db_models) == 0`). So after the LAST DB model is deleted, every
    replica that did not serve the /model/delete call keeps listing and routing
    it until it restarts (seen in testing: still served 20+ minutes later). Only
    called when a deregistration empties the DB, which is rare outside tests.
    """
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    body = {"spec": {"template": {"metadata": {"annotations": {RESTART_ANNOTATION: stamp}}}}}
    try:
        client.AppsV1Api().patch_namespaced_deployment(LITELLM_DEPLOYMENT, LITELLM_NAMESPACE, body)
        log.info("restarted %s/%s: %s", LITELLM_NAMESPACE, LITELLM_DEPLOYMENT, reason)
        return True
    except Exception as e:  # noqa: BLE001 — best effort; the model is already deregistered
        log.warning("could not restart %s/%s (%s): %s", LITELLM_NAMESPACE, LITELLM_DEPLOYMENT, reason, e)
        return False


def _after_removal(db_models: dict, removed: tuple[str, ...], what: str) -> None:
    """Follow-up once entries are gone: restart LiteLLM if none is left (see
    _restart_litellm), and have the reconcile loop look again now."""
    remaining = {mid for rows in db_models.values() for mid, _ in rows} - set(removed)
    if not remaining:
        _restart_litellm(f"{what} was the last DB model; replicas do not evict it on their own")
    _reconcile_now.set()


def _remove_rows(db_models: dict, ids: tuple[str, ...], what: str) -> bool:
    ok = True
    for model_id in ids:
        if not _delete_model_row(model_id):
            ok = False
    if ok:
        log.info("removed %d registry entr%s: %s", len(ids), "y" if len(ids) == 1 else "ies", what)
        _after_removal(db_models, ids, what)
    return ok


def deregister_model(claim: Claim, include_unowned: bool = True) -> bool:
    """Remove what LiteLLM holds for a resource. Idempotent.

    That is the entry with the resource's own id. With `include_unowned` (a
    resource that may be registered) also entries of an earlier version under
    its name, unless another live resource claims that name. A resource that may
    not be registered is passed include_unowned=False and can therefore never
    remove an entry it does not own.
    """
    with REGISTRY_LOCK:
        db_models = list_db_model_ids()
        if db_models is None:
            log.warning("deregister %s: LiteLLM unreachable — will retry on reconcile", claim.owner)
            return False
        ids = plan_removal(claim, db_models, _live_claims(), include_unowned)
        if not ids:
            return True
        return _remove_rows(db_models, ids, f"{claim.alias} ({claim.owner})")


# ---------------------------------------------------------------------------
# CR helpers
# ---------------------------------------------------------------------------

def _finalizers(obj: dict) -> list[str]:
    return list((obj.get("metadata") or {}).get("finalizers") or [])


def _has_deletion_timestamp(obj: dict) -> bool:
    return bool((obj.get("metadata") or {}).get("deletionTimestamp"))


def _patch_finalizers(custom: client.CustomObjectsApi, plural: str, ns: str, name: str,
                      finalizers: list[str]) -> bool:
    patch = {"metadata": {"finalizers": finalizers}}
    try:
        custom.patch_namespaced_custom_object(
            group=KIND_GROUP[plural], version=CR_VERSION, namespace=ns,
            plural=plural, name=name, body=patch, _request_timeout=K8S_TIMEOUT_SEC,
        )
        return True
    except ApiException as e:
        if e.status == 404:  # deleted out from under us — nothing to patch
            return True
        log.warning("patch finalizers on %s/%s (%s) failed: %s", ns, name, plural, e)
    except Exception as e:  # noqa: BLE001 — a timeout: tried again on the next event or pass
        log.warning("patch finalizers on %s/%s (%s) failed: %s", ns, name, plural, e)
    return False


def _emit_event(plural: str, meta: dict, reason: str, message: str) -> None:
    """Write a Warning Event on the resource. Best effort: the decision it
    reports has been taken either way."""
    ns = meta.get("namespace", "")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    body = {
        "metadata": {"generateName": "litellm-sync-", "namespace": ns},
        "involvedObject": {
            "apiVersion": f"{KIND_GROUP[plural]}/{CR_VERSION}", "kind": KIND_NAME[plural],
            "name": meta.get("name", ""), "namespace": ns, "uid": meta.get("uid", ""),
        },
        "type": "Warning", "reason": reason, "message": message,
        "source": {"component": "litellm-sync"},
        "firstTimestamp": stamp, "lastTimestamp": stamp, "count": 1,
    }
    try:
        client.CoreV1Api().create_namespaced_event(ns, body, _request_timeout=K8S_TIMEOUT_SEC)
    except Exception as e:  # noqa: BLE001 — reporting must never stop the controller
        log.warning("could not write Event %s on %s/%s: %s", reason, ns, meta.get("name"), e)


def _warn(plural: str, meta: dict, reason: str, message: str) -> None:
    """Log and report why a resource is not registered, once per WARN_REPEAT_SEC."""
    global _warned
    ns, name = meta.get("namespace", ""), meta.get("name", "")
    key = (str(meta.get("uid") or f"{ns}/{plural}/{name}"), reason, message)
    now = _now()
    with REGISTRY_LOCK:
        last = _warned.get(key)
        if last is not None and now - last < WARN_REPEAT_SEC:
            return
        _warned = {**{k: v for k, v in _warned.items() if now - v < WARN_REPEAT_SEC}, key: now}
    log.warning("%s/%s (%s): %s — %s", ns, name, plural, reason, message)
    _emit_event(plural, meta, reason, message)


def _claim_for(plural: str, obj: dict) -> Claim:
    meta = obj.get("metadata") or {}
    return Claim(namespace=meta.get("namespace", ""), plural=plural, name=meta.get("name", ""),
                 alias=_model_alias(plural, obj), created=str(meta.get("creationTimestamp") or ""),
                 uid=str(meta.get("uid") or ""))


def _standing(plural: str, obj: dict, event_type: str = "") -> tuple[str, str]:
    """Why a resource is not to be registered: (reason, message), or ("", "")
    when it is. `Gone` and `NotReady` are states, the others are refusals."""
    meta = obj.get("metadata") or {}
    if event_type == "DELETED" or _has_deletion_timestamp(obj):
        return ("Gone", "")
    if meta.get("namespace", "") not in REGISTER_NAMESPACES:
        return ("NamespaceNotAllowed", "models are registered from the namespace(s) "
                f"{', '.join(sorted(REGISTER_NAMESPACES))} only; this resource is ignored")
    if not _spec(obj).get("model"):
        return ("NotReady", "")
    if plural in BEDROCK_KINDS:
        return bedrock_spec_problem(_spec(obj)) or ("", "")
    return ("", "")


def _release(custom: client.CustomObjectsApi, plural: str, obj: dict, claim: Claim,
             include_unowned: bool) -> None:
    """Remove what LiteLLM holds for a resource, then let go of our finalizer.
    The finalizer stays until LiteLLM confirms, so a failed call is retried on
    the next event or reconcile pass."""
    if not deregister_model(claim, include_unowned=include_unowned):
        log.warning("keeping finalizer on %s until deregistration succeeds", claim.owner)
        return
    current = _finalizers(obj)
    if FINALIZER not in current:
        return
    remaining = [f for f in current if f != FINALIZER]
    if _patch_finalizers(custom, plural, claim.namespace, claim.name, remaining):
        log.info("removed finalizer from %s", claim.owner)


def process(custom: client.CustomObjectsApi, plural: str, obj: dict, event_type: str = "") -> None:
    """Bring LiteLLM in line with one resource (serving tier or BedrockModel).

    One resource at a time, under the registry lock: the watch threads and the
    reconcile pass then never decide on half of each other's work."""
    with REGISTRY_LOCK:
        _process(custom, plural, obj, event_type)


def _process(custom: client.CustomObjectsApi, plural: str, obj: dict, event_type: str) -> None:
    meta = obj.get("metadata") or {}
    name = meta.get("name")
    ns = meta.get("namespace", "")
    if not name:
        return
    claim = _claim_for(plural, obj)
    reason, message = _standing(plural, obj, event_type)

    if reason in ("Gone", "NamespaceNotAllowed"):
        _forget(claim.owner)
        if reason != "Gone":
            _warn(plural, meta, reason, message)
        # Only a resource that may be registered speaks for entries of an
        # earlier version under its name.
        _release(custom, plural, obj, claim, include_unowned=ns in REGISTER_NAMESPACES)
        return

    # Live resource in a registered namespace: keep our finalizer on it.
    current = _finalizers(obj)
    if FINALIZER not in current:
        if _patch_finalizers(custom, plural, ns, name, current + [FINALIZER]):
            log.info("added finalizer to %s/%s", ns, name)

    if reason == "NotReady":
        _forget(claim.owner)
        return
    if reason:
        # A spec that must not be served holds no entry and no name.
        _forget(claim.owner)
        _warn(plural, meta, reason, message)
        deregister_model(claim)
        return

    _remember(claim)
    plan = register_model(claim, _litellm_params_for(plural, obj) or {})
    if plan is not None and plan.action == "refuse":
        _warn(plural, meta, "NameTaken", f"{plan.message}; this resource is not registered")


# ---------------------------------------------------------------------------
# Watch loop (one thread per kind, cluster-wide)
# ---------------------------------------------------------------------------

def watch_kind(plural: str) -> None:
    while not stop_event.is_set():
        try:
            custom = client.CustomObjectsApi()
            w = watch.Watch()
            stream = w.stream(
                custom.list_cluster_custom_object,
                group=KIND_GROUP[plural], version=CR_VERSION, plural=plural,
                timeout_seconds=WATCH_TIMEOUT_SEC,
            )
            for event in stream:
                if stop_event.is_set():
                    w.stop()
                    break
                obj = event.get("object")
                if not isinstance(obj, dict) or "metadata" not in obj:
                    continue  # 410 Gone / status object — let the loop re-list
                process(custom, plural, obj, str(event.get("type") or ""))
        except ApiException as e:
            # 404 = CRD not installed (e.g. the llm-d kinds before the
            # inference-gateway app has synced its GIE CRDs). Back off quietly; don't spin.
            if e.status == 404:
                time.sleep(60)
            else:
                log.warning("watch %s error (HTTP %s): %s — reconnecting", plural, e.status, e.reason)
                time.sleep(5)
        except Exception as e:  # noqa: BLE001 — never let the watch thread die
            log.warning("watch %s error: %s — reconnecting", plural, e)
            time.sleep(5)


# ---------------------------------------------------------------------------
# Reconcile loop (backstop for missed events / controller downtime)
# ---------------------------------------------------------------------------

def _list_kind(custom: client.CustomObjectsApi, plural: str) -> list | None:
    """Every resource of one kind. [] when the kind is not installed (404: it
    then has no resources); None when the list failed and nothing is known."""
    try:
        return custom.list_cluster_custom_object(
            group=KIND_GROUP[plural], version=CR_VERSION, plural=plural,
            _request_timeout=K8S_TIMEOUT_SEC,
        ).get("items", [])
    except ApiException as e:
        if e.status == 404:
            return []
        log.warning("reconcile: list %s failed: %s", plural, e)
    except Exception as e:  # noqa: BLE001 — a timeout or a dropped connection is "not listed" too
        log.warning("reconcile: list %s failed: %s", plural, e)
    return None


def _refresh_claims(custom: client.CustomObjectsApi) -> tuple[dict[str, list], bool]:
    """List every kind and renew what is known of each kind that listed.
    Returns the resources per listed kind, and whether every kind listed.
    Under the lock, so a watch event cannot be lost between list and renewal."""
    listed: dict[str, list] = {}
    with REGISTRY_LOCK:
        for plural in KINDS:
            items = _list_kind(custom, plural)
            if items is None:
                continue        # keep what is known of this kind
            listed = {**listed, plural: items}
            _replace_kind(plural, [_claim_for(plural, o) for o in items if _standing(plural, o) == ("", "")])
    complete = len(listed) == len(KINDS)
    if complete:
        global _all_listed_at
        _all_listed_at = _now()
    return listed, complete


def _sweep() -> None:
    """Remove entries no live resource stands behind, once they have been so
    for SWEEP_GRACE_SEC. Call only when every kind was listed."""
    global _sweep_seen
    with REGISTRY_LOCK:
        db_models = list_db_model_ids()
        if db_models is None:
            return
        candidates = plan_sweep(db_models, _live_claims())
        now = _now()
        seen = {mid: _sweep_seen.get(mid, now) for mid in candidates}
        for mid in seen:
            if mid not in _sweep_seen:
                log.info("reconcile: model %s (entry %s) has no resource — removed if still so in %ds",
                         candidates[mid], mid, SWEEP_GRACE_SEC)
        due = tuple(mid for mid, first in seen.items() if now - first >= SWEEP_GRACE_SEC)
        removed = bool(due) and _remove_rows(
            db_models, due, "no resource: " + ", ".join(sorted({candidates[mid] for mid in due})))
        _sweep_seen = {mid: first for mid, first in seen.items() if not (removed and mid in due)}


def reconcile_once(custom: client.CustomObjectsApi) -> None:
    """Repair finalizers and registrations, then sweep entries without a resource.

    The whole pass holds the registry lock. A watch event for a resource the
    pass has listed then waits until the pass is over: handled in between, a
    deletion would be undone when the pass reached its older copy of the
    resource. Every call inside has a time limit, so the wait is bounded."""
    with REGISTRY_LOCK:
        listed, complete = _refresh_claims(custom)
        for plural, items in listed.items():
            for obj in items:
                process(custom, plural, obj)
        if not complete:
            # Sweeping on a partial view would remove the entries of every model
            # of the kind that did not list.
            log.warning("reconcile: not every kind could be listed — entries without a resource are left alone")
            return
        _sweep()


def reconcile_loop() -> None:
    while not stop_event.is_set():
        _reconcile_now.clear()
        try:
            reconcile_once(client.CustomObjectsApi())
        except Exception as e:  # noqa: BLE001
            log.warning("reconcile error: %s", e)
        if stop_event.wait(RECONCILE_MIN_GAP_SEC):
            return
        _reconcile_now.wait(timeout=RECONCILE_INTERVAL_SEC)


# ---------------------------------------------------------------------------
# Health server
# ---------------------------------------------------------------------------

def _health_status() -> tuple[int, str]:
    """(HTTP status, body) for the probe.

    Startup and every reconcile pass list every watched kind. Until one
    complete pass has happened the watch and reconcile threads have not even
    started, and after two failed passes in a row the controller no longer
    sees its resources: in both cases it must not look healthy. (Listing only
    vllmendpoints here, as before, left the pod green while another kind was
    denied and nothing was being registered.)
    """
    listed_at = _all_listed_at
    if listed_at is None:
        return 503, "starting: not every CR kind has been listed yet"
    age = _now() - listed_at
    if age > LIST_MAX_AGE_SEC:
        return 503, f"no complete list of the CR kinds for {int(age)} s"
    try:
        client.CustomObjectsApi().list_cluster_custom_object(
            group=SERVING_GROUP, version=CR_VERSION, plural="vllmendpoints", limit=1,
        )
    except ApiException as e:
        # ONLY 404 is benign: the CRD isn't installed (a Bedrock-only /
        # kro=false install has no vllmendpoints CRD), and the watch/
        # reconcile loops back off until it appears. Any OTHER status is a
        # real fault the probe MUST surface — in particular 403/401 means
        # the ServiceAccount can't list the CRs it exists to reconcile
        # (broken/rolled-back RBAC), so the controller registers nothing;
        # reporting healthy there would hide a dead controller behind a
        # green probe.
        if e.status == 404:
            return 200, "ok (vllmendpoints CRD not installed)"
        return 503, f"kubernetes API error {e.status}: {e.reason}"
    except Exception as e:  # noqa: BLE001
        return 503, str(e)
    return 200, "ok"


def _health_server() -> None:
    """Tiny :8080 server — 200 only when the controller can list its kinds."""
    import http.server

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, body = _health_status()
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_: object) -> None:
            pass

    http.server.HTTPServer(("", 8080), Handler).serve_forever()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    if not LITELLM_MASTER_KEY:
        log.error("LITELLM_MASTER_KEY is empty — cannot authenticate to LiteLLM")
        return 1

    config.load_incluster_config()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    threading.Thread(target=_health_server, daemon=True).start()
    # Know every live resource before the first registration: a free name goes
    # to the oldest resource that asks for it, not to the watch that starts first.
    while not stop_event.is_set():
        _, complete = _refresh_claims(client.CustomObjectsApi())
        if complete:
            break
        log.warning("startup: not every kind could be listed — retrying")
        stop_event.wait(RECONCILE_MIN_GAP_SEC)
    for plural in KINDS:
        threading.Thread(target=watch_kind, args=(plural,), daemon=True, name=f"watch-{plural}").start()
    threading.Thread(target=reconcile_loop, daemon=True, name="reconcile").start()

    log.info(
        "litellm-sync started: kinds=%s namespaces=%s finalizer=%s litellm=%s reconcile=%ds",
        ",".join(KINDS), ",".join(sorted(REGISTER_NAMESPACES)), FINALIZER, LITELLM_BASE_URL,
        RECONCILE_INTERVAL_SEC,
    )

    while not stop_event.is_set():
        time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
