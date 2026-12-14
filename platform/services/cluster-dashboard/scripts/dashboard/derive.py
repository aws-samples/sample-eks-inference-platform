"""Compute every dashboard section from the Kubernetes view and the latest
source inputs. Pure: the same view, inputs and time always give the same
sections, which is what the /data.json golden test checks.

`view` maps a cache name to its projected objects (see app.cache_specs);
`inputs` holds the polled sources' latest results (missing keys mean "no data
yet").
"""
from __future__ import annotations

from dashboard import cost as dcost
from dashboard import models as m
from dashboard.activity import event_item
from dashboard.approvals import health_agent
from dashboard.classify_common import Context
from dashboard.logs import tail_text
from dashboard.memory import Memory
from dashboard.model_fields import last_loads
from dashboard.states import classify
from pha import loading


# The window behind every number, so the UI can label it ("5 min avg", "now").
WINDOWS = {"traffic": "5m", "now": "60s", "latency": "5m", "gpu": "now"}


def _first(view: dict, name: str) -> dict:
    items = view.get(name) or []
    return items[0] if items else {}


def _budgets(view: dict) -> dict[str, int]:
    """Engine budget of every serving CR (pha.loading.engine_budget of its extraEnv)."""
    return {cr["metadata"]["name"]: loading.engine_budget((cr.get("spec") or {}).get("extraEnv"))
            for _p, mode in m.SERVING_KINDS for cr in view.get(mode, [])}


def _bedrock_hourly(models: list[dict], inputs: dict) -> float | None:
    """Bedrock spend per hour (LiteLLM's spend rate), None while LiteLLM's metrics are not read."""
    if inputs.get("litellm_traffic") is None:
        return None
    return round(sum(md["costHr"] or 0 for md in models if md["tier"] == "bedrock"), 4)


# In the view: whether every Kubernetes list has loaded (app.view sets it).
SYNCED_KEY = "_synced"

def _loading_pods(ctx: Context) -> set[str]:
    return {p["metadata"]["name"] for p in ctx.pods
            if loading.is_loading(p, ctx.now, ctx.budgets.get(ctx.owner.get(p["metadata"]["name"], ""),
                                                             loading.DEFAULT_BUDGET_SEC))}


def _feed(view: dict, ctx: Context, memory: Memory, loading_pods: set[str], models: list[dict],
          claims: list[dict]) -> list[dict]:
    """Add this pass's events and transitions to the activity feed; return the feed."""
    for e in view.get("events-inference", []) + view.get("events-nodeclaim", []):
        io, meta = e.get("involvedObject") or {}, e.get("metadata") or {}
        if e.get("reason") == "Unhealthy" and io.get("name") in loading_pods:
            continue                    # readiness probe of a loading model: expected
        item = event_item(e, ctx.owner.get(io.get("name", "")) if io.get("kind") == "Pod" else None)
        if item:
            memory.activity.add(item, key=("event", meta.get("namespace"), meta.get("name") or io.get("name"),
                                           e.get("reason")))
    memory.activity.observe(ctx.now, models, ctx.nodes, ctx.argocd, claims, synced=view.get(SYNCED_KEY, True))
    return memory.activity.items(ctx.now)


def compute(view: dict, inputs: dict, settings, yaml_load=None, now: float | None = None,
            memory: Memory | None = None) -> tuple[dict, list[str]]:
    """(sections, notes). `notes` are data problems worth surfacing (for
    example an invalid price ConfigMap, replaced by the shipped table); they
    never stop the computation. The app publishes them in the status section
    and logs them when they change. `now` (seconds since the epoch) times the
    states (dashboard.states); `memory` is what the derive loop keeps between
    passes (a fresh one: the result of a first pass)."""
    memory = memory if memory is not None else Memory()
    notes = []
    nodes, alerts = m.node_records(view.get("nodes", []))
    m.apply_usage(nodes, inputs.get("usage"))
    endpoints = m.endpoint_records({mode: view.get(mode, []) for _p, mode in m.SERVING_KINDS})
    pods = m.pod_records(view.get("pods", []), [ep["name"] for ep in endpoints])

    try:
        tables = dcost.merge_prices((_first(view, "cm-node-prices").get("data") or {}).get("prices.json"))
    except ValueError as e:
        tables = dcost.merge_prices(None)
        notes.append(f"cluster-dashboard-node-prices: invalid prices.json ({e})")
    region = dcost.detect_region(nodes, settings.aws_region)
    live = (inputs.get("live_prices") or {}).get(region, {})
    prices = dict(tables.get(region, {}), **live)
    spot = (inputs.get("spot_prices") or {}).get(region, {})
    cost = dcost.compute_cost(nodes, region, prices, bool(live), spot)

    static = []
    if yaml_load is not None:
        raw = (_first(view, "cm-litellm-config").get("data") or {}).get("config.yaml", "")
        try:
            static = m.bedrock_from_config(yaml_load(raw) or {}) if raw else []
        except Exception as e:  # malformed YAML in litellm-config
            notes.append(f"litellm-config: cannot parse config.yaml ({type(e).__name__})")
    bedrock = m.merge_bedrock(static, m.bedrock_from_crs(view.get("bedrockmodels", [])))

    met = dict(m.EMPTY_LITELLM, **(inputs.get("litellm_api") or {}), perModel=inputs.get("litellm_traffic") or {})
    models = m.build_models(endpoints, bedrock, met, pods, nodes, now, vllm_latency=inputs.get("vllm_latency"),
                            traffic_known=inputs.get("litellm_traffic") is not None)
    cost = dict(cost, bedrockHourly=_bedrock_hourly(models, inputs))
    dcgm = inputs.get("dcgm")
    gpu = m.gpu_records(nodes, pods, endpoints, dcgm) if dcgm is not None else []
    nodes = m.enrich_nodes(nodes, pods, dcgm)

    events = view.get("events-inference", [])
    claims = m.nodeclaim_records(view.get("nodeclaims", []))
    provisioning = m.provisioning_warnings(
        m.active_provisioning(m.events_of_kind(view.get("events-nodeclaim", []), "NodeClaim"), claims))
    pods_by_name = {(p["metadata"].get("namespace"), p["metadata"]["name"]): p for p in view.get("pods", [])}
    logs = inputs.get("logs") or {}
    argocd = m.argocd_records(view.get("argocd", []))
    ctx = Context(now=now if now is not None else 0.0, endpoints=endpoints, models=models,
                  pods=[p for p in view.get("pods", []) if p["metadata"].get("namespace") == "inference"],
                  owner={p["name"]: p["model"] for p in pods if p.get("model")}, budgets=_budgets(view),
                  nodes=nodes, raw_nodes=view.get("nodes", []), claims=claims, provisioning=provisioning,
                  argocd=argocd, health=met.get("health") or {}, logs=logs, first_seen=memory.first_seen)
    states, attention, model_states = classify(ctx)
    memory.first_seen.sweep()
    memory.last_loads = last_loads(ctx.pods, ctx.owner, memory.last_loads)
    for model in models:
        model["state"] = model_states.get(model["name"], "serving")
        model["lastLoad"] = memory.last_loads.get(model["name"]) if model["tier"] != "bedrock" else None
    loading_pods = _loading_pods(ctx)
    activity = _feed(view, ctx, memory, loading_pods, models, claims)
    m.deploy_diagnostics(
        models, pods, m.events_of_kind(events, "Pod"), provisioning,
        pod_status=lambda name: (pods_by_name.get(("inference", name)) or {}).get("status"),
        log_tail=lambda name, _container: "\n".join(tail_text(logs.get(name))), muted_pods=loading_pods)
    ext = m.cost_ext(models, met)

    hpas = view.get("hpas", [])
    ttft, itl = inputs.get("latency") or ({}, {})
    autoscaling = (m.autoscaling_status(endpoints, hpas, m.events_of_kind(events, "HorizontalPodAutoscaler"),
                                        ttft, itl) if hpas else [])
    m.attach_scale(models, autoscaling)

    lb = ((_first(view, "ingress").get("status") or {}).get("loadBalancer") or {}).get("ingress") or [{}]
    links = m.build_links(lb[0].get("hostname", "") or "", settings.open_webui_url, settings.litellm_url,
                          settings.langfuse_url, settings.argocd_url)
    available, pending = (inputs.get("approvals") or (False, 0))[:2]

    return {
        "nodes": nodes, "gpuSummary": m.gpu_summary(nodes), "pods": pods, "endpoints": endpoints,
        "nodeAlerts": alerts, "cost": cost, "models": models, "teams": met.get("teams", []), "gpu": gpu,
        "argocd": argocd, "autoscaling": autoscaling, "costExt": ext, "provisioning": provisioning,
        "states": states, "attention": attention, "windows": WINDOWS, "activity": activity,
        "nodePools": m.nodepool_records(view.get("nodepools", [])), "nodeClaims": claims,
        "approvals": {"available": available, "pending": pending},
        "logs": logs,
        "healthAgent": health_agent(inputs.get("approvals"), now if now is not None else 0.0),
        "meta": {"cluster": settings.cluster_name, "region": cost.get("region", "") or settings.aws_region,
                 "links": links},
    }, notes
