"""KEDA/HPA state per pool and the latency of llm-d pools from Prometheus."""
from __future__ import annotations

from dashboard.quantities import _int_or, quantity


def quantile_map(results: list[dict]) -> dict:
    """PromQL vector grouped by (pool, role) -> value; NaN (no samples) dropped."""
    out = {}
    for s in results:
        m = s.get("metric", {})
        try:
            v = float(s["value"][1])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if v == v:
            out[(m.get("pool", ""), m.get("role", ""))] = v
    return out


def _pick(b: dict, pool: str, role: str):
    if (pool, role) in b:
        return b[(pool, role)]
    # llm-d single pools label their pods role=decode while the HPA target is
    # <name>-llmd (role ""): fall back to any role of the same pool.
    for (p, _r), v in b.items():
        if p == pool:
            return v
    return None


def autoscaling_status(endpoints: list[dict], hpas: list[dict], hpa_events: list[dict],
                       ttft: dict, itl: dict) -> list[dict]:
    """Per-pool KEDA/HPA state: current and desired within min..max, the
    driving signal against its target, capped-at-max, p95 latency, recent
    scale events. Pool and role come from the scale target's suffix:
    <pool>-prefill, <pool>-decode, <pool>-llmd."""
    mode_by_pool = {ep["name"]: ep.get("mode", "") for ep in endpoints}
    min_by_pool = {ep["name"]: ep.get("minReplicas") for ep in endpoints}
    rescales: dict = {}
    for e in hpa_events:
        if e.get("reason") == "SuccessfulRescale":
            rescales.setdefault(e.get("obj", ""), []).append({"ts": e.get("ts", ""), "msg": e.get("message", "")})
    out = []
    for h in hpas:
        meta, spec, st = h.get("metadata", {}) or {}, h.get("spec", {}) or {}, h.get("status", {}) or {}
        dep = (spec.get("scaleTargetRef", {}) or {}).get("name", "")
        if dep.endswith("-prefill"):
            pool, role, sig, unit = dep[:-len("-prefill")], "prefill", "queue depth", "req"
        elif dep.endswith("-decode"):
            pool, role, sig, unit = dep[:-len("-decode")], "decode", "KV-cache", "%"
        elif dep.endswith("-llmd"):
            # An LLMDEndpoint is sized on the requests in flight per replica (targetInflight).
            pool, role, sig, unit = dep[:-len("-llmd")], "", "requests in flight", "req"
        else:
            pool, role, sig, unit = dep, "", "queue depth", "req"
        # Driving signal: the external metric with the highest value/target.
        best = None
        curs = st.get("currentMetrics", []) or []
        for i, ms in enumerate(spec.get("metrics", []) or []):
            tgt = quantity(((ms.get("external", {}) or {}).get("target", {}) or {}).get("averageValue"))
            val = 0.0
            if i < len(curs):
                val = quantity((((curs[i] or {}).get("external", {}) or {}).get("current", {}) or {}).get("averageValue"))
            ratio = (val / tgt) if tgt > 0 else 0.0
            if best is None or ratio > best[2]:
                best = (val, tgt, ratio)
        val, tgt, _ = best or (0.0, 0.0, 0.0)
        tt, it = _pick(ttft, pool, role), _pick(itl, pool, role)
        mn = _int_or(spec.get("minReplicas"), 1)
        if dep.endswith("-llmd") and min_by_pool.get(pool) == 0:
            # KEDA gives the HPA of a scale-to-zero model minReplicas 1 and moves
            # the Deployment between 0 and 1 itself: the model's minimum is the real one.
            mn = 0
        mx = int(spec.get("maxReplicas", 1) or 1)
        des = int(st.get("desiredReplicas", 0) or 0)
        out.append({
            "pool": pool, "role": role, "mode": mode_by_pool.get(pool, ""),
            "deployment": dep, "signal": sig, "unit": unit,
            "value": round(val, 2), "target": round(tgt, 2),
            "ttftMs": round(tt * 1000) if tt else None,
            "itlMs": round(it * 1000, 1) if it else None,
            "min": mn, "max": mx, "current": int(st.get("currentReplicas", 0) or 0), "desired": des,
            "atMax": des >= mx and mx > mn,            # pinned at the ceiling and wanting more
            "saturated": tgt > 0 and val >= 0.9 * tgt,  # within 10 % of the target
            "lastScale": st.get("lastScaleTime", ""),
            "events": sorted(rescales.get(meta.get("name", ""), []), key=lambda x: x["ts"], reverse=True)[:6],
        })
    out.sort(key=lambda x: (x["pool"], x["role"]))
    return out


def attach_scale(models: list[dict], autoscaling: list[dict]) -> None:
    """Replace spec replica counts with the live HPA view for scaled models."""
    by_pool: dict = {}
    for a in autoscaling:
        by_pool.setdefault(a["pool"], []).append(a)
    for m in models:
        sc = by_pool.get(m["name"])
        if sc:
            m["scale"] = sc
            m["availableReplicas"] = sum(x["current"] for x in sc)
            m["replicas"] = sum(x["desired"] for x in sc)
