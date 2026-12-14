"""The single-file UI (cluster-topology.html).

Escaping: the page's own script is run in Node (tests/ui_render.js, a minimal
DOM stand-in) on the golden /data.json with every string replaced by a
hostile value, and every HTML string it writes is checked. Skipped when Node
is not installed; the static checks below always run.
"""
import copy
import json
import os
import re
import shutil
import subprocess

import pytest

from dash_testlib import FIXTURE_NOW, fixture_app, fixture_kube

HERE = os.path.dirname(os.path.abspath(__file__))
HTML = os.path.join(os.path.dirname(HERE), "cluster-topology.html")
PAYLOAD = "<x-pwn a=\"1\" b='2'>&"


def page():
    with open(HTML, encoding="utf-8") as f:
        return f.read()


def script():
    p = page()
    return p[p.index("<script>") + len("<script>"):p.rindex("</script>")]


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------

def test_one_escaping_helper_covering_five_characters():
    s = script()
    assert len(re.findall(r"\.replace\(\s*/\[[^\]]*<", s)) == 1, "exactly one escaping function"
    m = re.search(r"const esc = \(s\) =>(.*?);\n", s, re.S)
    assert m, "esc() not found"
    for ch, ent in (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"), ('"', "&quot;"), ("'", "&#39;")):
        assert ent in m.group(1), f"esc() must escape {ch}"


def test_inline_handlers_never_build_javascript_from_values():
    """Values go into data-* attributes; an inline handler reads this.dataset.
    HTML escaping cannot protect a value inside a JavaScript string in an
    attribute: the browser decodes the entity before running the code."""
    offenders = re.findall(r'\bon[a-z]+="[^"]*\$\{[^"]*"', page())
    assert offenders == []


# ---------------------------------------------------------------------------
# Rendering hostile data
# ---------------------------------------------------------------------------

def hostile(v):
    if isinstance(v, str):
        return PAYLOAD + v
    if isinstance(v, list):
        return [hostile(x) for x in v]
    if isinstance(v, dict):
        return {k: hostile(x) for k, x in v.items()}
    return v


def render(sections, investigations=(), search=""):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    out = subprocess.run([node, os.path.join(HERE, "ui_render.js"), HTML], check=True, capture_output=True,
                         text=True, timeout=60,
                         input=json.dumps({"sections": sections, "investigations": list(investigations),
                                           "search": search}, default=str))
    return json.loads(out.stdout)


def store_sections():
    app = fixture_app()
    app.derive_once()
    return app, app.store.get()[1]


# Kubernetes paths of the recorded cluster (fixtures/k8s.json.in), for derived().
PODS, NODES = "/api/v1/pods", "/api/v1/nodes"
CLAIMS, NODEPOOLS = "/apis/karpenter.sh/v1/nodeclaims", "/apis/karpenter.sh/v1/nodepools"
LLMD = "/apis/kro.run/v1alpha1/namespaces/inference/llmdendpoints"
VLLM = "/apis/kro.run/v1alpha1/namespaces/inference/vllmendpoints"
MULTINODE = "/apis/kro.run/v1alpha1/namespaces/inference/multinodeendpoints"
NODECLAIM_EVENTS = ("/api/v1/events", "involvedObject.kind=NodeClaim")
GPU_NODE = "ip-10-10-7-165.eu-central-1.compute.internal"


def items(lists, path):
    return lists[path]["items"]


def obj(lists, path, name):
    return next(o for o in items(lists, path) if o["metadata"]["name"] == name)


def derived(change=None, later=None, inputs=None):
    """Store sections the backend derives from the recorded cluster after
    `change(lists)` edited its Kubernetes objects (FakeKube lists) and
    `inputs` replaced polled inputs. With `later` (seconds), a second pass
    runs that long after the recording, with the memory of the first (as
    the app does). The UI then sees states, attention and model state that
    follow from its inputs, never hand-patched derived fields."""
    kube = fixture_kube()
    if change:
        change(kube.lists)
    clock = [FIXTURE_NOW]
    app = fixture_app(kube=kube, clock=lambda: clock[0])
    for k, v in (inputs or {}).items():
        app.set_input(k, v)
    app.derive_once()
    if later:
        clock[0] += later
        app.derive_once()
    return app.store.get()[1]


INVESTIGATION = {"id": "0b6c2f3e-8a51-4f7d-9c1e-2a3b4c5d6e7f", "resource_kind": "Pod", "resource_name": "x",
                 "findings": {"summary": "s", "severity": "HIGH", "risk_assessment": "r",
                              "fix_commands": ["kubectl get pods"]}}


def hostile_sections(sections=None):
    """Every string hostile, except source names and states (the page looks
    sources up by name); one source failing and one stale so the panel notes
    render with hostile reasons."""
    sections = sections if sections is not None else store_sections()[1]
    sources = sections["status"]["sources"]
    bad = hostile(sections)
    bad["status"]["sources"] = [dict(hostile(x), name=x["name"], state=x["state"]) for x in sources]
    for x in bad["status"]["sources"]:
        if x["name"] == "litellm-api":
            x.update(state="error", lastSuccess=1795168000.0)
        if x["name"] == "dcgm":
            x.update(state="stale", lastSuccess=1795168000.0)
    bad["status"]["degraded"] = [{"package": PAYLOAD, "effect": PAYLOAD}]
    bad["meta"]["links"] = [{"label": "LiteLLM Admin", "url": "javascript:alert(1)", "icon": "x", "desc": "d"}]
    return bad


def assert_escaped(written):
    views = {w["id"] for w in written}
    assert {"kpis", "models-body", "teams-grid", "cost-by-user", "infra-attn", "infra-gpu", "infra-platform",
            "infra-nodepools", "health-alerts", "drawer", "q-res", "src-pop", "degraded-banner"} <= views
    for w in written:
        html = w["html"]
        assert "<x-pwn" not in html, f"unescaped value in #{w['id']}"
        assert html.count("x-pwn") == html.count("&lt;x-pwn a=&quot;1&quot; b=&#39;2&#39;&gt;&amp;"), \
            f"partly escaped value in #{w['id']}"
        for handler in re.findall(r'\bon[a-z]+="([^"]*)"', html):
            assert "x-pwn" not in handler, f"value inside an inline handler in #{w['id']}"
        assert "javascript:" not in html


def test_hostile_values_are_always_escaped():
    out = render(hostile_sections(), [hostile(INVESTIGATION)], search="x-pwn")
    written = out["written"]
    assert_escaped(written)
    last = {w["id"]: w["html"] for w in written}
    assert "unavailable since" in last["teams-grid"] and "as of" in last["infra-gpu"]


def hostile_scene(plain):
    """`plain` with every string hostile except what picks the code that draws
    a model scaled to zero and one waking from zero: the model states and
    tiers, the kinds and timing of states and alerts, and a waiting pod's
    phase, age and empty node name (with a hostile state the page draws every
    model as "deploying")."""
    bad = hostile_sections(plain)
    for m, was in zip(bad["models"], plain["models"]):
        m.update(tier=was["tier"], state=was["state"])
    for p, was in zip(bad["pods"], plain["pods"]):
        p.update(phase=was["phase"], created=was["created"], node=p["node"] if was["node"] else "")
    for k in ("states", "attention"):
        for x, was in zip(bad[k], plain[k]):
            x.update({f: was[f] for f in ("kind", "sev", "since", "budget", "phase", "progress") if f in was})
    return bad


def place_mistral(lists):
    """mistral-7b's waking pod got a node: the GPU node, now a gpu-shared node with 4 slices."""
    as_shared_node(lists)
    pod = obj(lists, PODS, "mistral-7b-llmd-5b7c9d6f4-k8x2p")
    pod["spec"]["nodeName"] = GPU_NODE
    pod["status"] = {"phase": "Running", "conditions": [{"type": "PodScheduled", "status": "True",
                                                         "lastTransitionTime": "2026-11-20T09:59:00Z"}]}


def test_hostile_values_are_escaped_in_the_scale_to_zero_states():
    plain = store_sections()[1]
    out = render(hostile_scene(plain), [hostile(INVESTIGATION)], search="x-pwn")
    assert_escaped(out["written"])
    last = {w["id"]: w["html"] for w in out["written"]}
    assert '<span class="st zero">scaled to zero</span>' in last["models-body"]
    assert '<span class="st info">waking</span>' in last["models-body"]
    assert "1 waking" in last["kpis"] and "1 scaled to zero" in last["kpis"]
    assert "Scaled to zero, holding no GPU" in last["infra-gpu"] and "waking from zero" in last["infra-attn"]
    assert any(w["id"] == "drawer" and '<span class="stag zero">scaled to zero</span>' in w["html"]
               for w in out["written"])

    # The waking model's pod on a GPU node: its slot is drawn.
    out = render(hostile_scene(derived(place_mistral)))
    assert_escaped(out["written"])
    gpu = {w["id"]: w["html"] for w in out["written"]}["infra-gpu"]
    assert "mistral-7b</b> · llm-d · waking " in gpu and gpu.count('class="mchip t-') == 2


def test_plain_values_render_unchanged():
    out = render(store_sections()[1])
    models = next(w["html"] for w in out["written"] if w["id"] == "models-body")
    assert 'data-model="qwen2-5-3b-instruct"' in models and ">qwen2-5-3b-instruct<" in models


# ---------------------------------------------------------------------------
# Scale to zero: an llm-d model idle at zero replicas, and one waking from zero
# (fixture models phi-4-mini and mistral-7b)
# ---------------------------------------------------------------------------

def panels(sections):
    out = render(sections)
    last = {w["id"]: w["html"] for w in out["written"]}
    return last, [w["html"] for w in out["written"] if w["id"] == "drawer"]


def row(table, name):
    part = table[table.index(f'data-model="{name}"'):]
    return part[:part.index("</tr>")]


def drawer_of(drawers, name):
    return next(d for d in drawers if f'font-weight:800">{name}<' in d)


def with_model(sections, name, **changes):
    return dict(sections, models=[dict(m, **changes) if m["name"] == name else m for m in sections["models"]])


def test_models_view_words_scaled_to_zero_and_waking():
    """Before: a model at zero replicas read "running" with a green dot, and a
    model waking from zero read "deploying" in amber. The words of the other
    models are the backend's model `state` (overhaul contract)."""
    _, sections = store_sections()
    last, _ = panels(sections)
    zero, waking = row(last["models-body"], "phi-4-mini"), row(last["models-body"], "mistral-7b")
    assert '<span class="st zero">scaled to zero</span>' in zero and "running" not in zero
    assert 'title="autoscaling 0/2 replicas"' in zero
    assert '<span class="st info">waking</span>' in waking and "deploying" not in waking
    assert '<span class="st ok">serving</span>' in row(last["models-body"], "qwen2-5-3b-instruct")
    assert '<span class="st info">waiting for capacity</span>' in row(last["models-body"], "gemma-12b")
    assert '<span class="st bad">failed</span>' in row(last["models-body"], "broken")
    # The Overview lists the six busiest models; the fixture has seven.
    self_hosted = dict(sections, models=[m for m in sections["models"] if m["tier"] != "bedrock"])
    overview = panels(self_hosted)[0]["ov-models"]
    assert '<span class="dot zero"></span><span class="m-name">phi-4-mini<' in overview
    assert '<span class="dot info"></span><span class="m-name">mistral-7b<' in overview
    assert '<span class="dot ok"></span><span class="m-name">qwen2-5-3b-instruct<' in overview


def only_serving(lists):
    """The recorded cluster with only its serving models (qwen2-5-3b-instruct and the Bedrock ones)."""
    lists[LLMD] = {"items": []}
    lists[PODS] = {"items": [p for p in items(lists, PODS) if "-llmd-" not in p["metadata"]["name"]]}


def test_overview_counts_only_serving_models_as_live():
    _, sections = store_sections()
    last, _ = panels(sections)
    assert ('<div class="kpi-val">7</div><div class="kpi-sub">3 live · 1 waiting for capacity · 1 waking · '
            '1 scaled to zero · 1 failing</div>') in last["kpis"]
    calm = derived(only_serving)
    assert '<div class="kpi-sub">3 live</div>' in panels(calm)[0]["kpis"]


# The router holds a woken model's request for coldStartTimeoutSeconds (600)
# plus the backend's margin: mistral-7b, woken at 09:57, is overdue after 10:09
# (test_dash_states).
PAST_THE_HOLD = 15 * 60


# The health-check rule waits 5 minutes; still within mistral-7b's router hold.
HEALTH_LATER = 6 * 60


def test_model_drawer_shows_the_state_the_real_minimum_and_the_signal():
    _, sections = store_sections()
    _, drawers = panels(sections)
    zero = drawer_of(drawers, "phi-4-mini")
    assert '<span class="dot zero"></span>' in zero and '<span class="st zero">scaled to zero</span>' in zero
    assert '<span class="stag zero">scaled to zero</span><span class="cnt">0 / 2 · min 0</span>' in zero
    assert "requests in flight" in zero and "queue depth" not in zero
    assert "Deployment</div>" not in zero, "nothing is deploying"
    waking = drawer_of(drawers, "mistral-7b")
    assert '<span class="dot info"></span>' in waking and '<span class="st info">waking</span>' in waking
    assert '<span class="stag info">waking</span><span class="cnt">1 / 2 · min 0</span>' in waking
    assert "Deployment</div>" in waking and "FailedScheduling" in waking, "what it waits for stays visible"
    running = drawer_of(drawers, "qwen2-5-3b-instruct")
    assert '<span class="dot ok"></span>' in running and '<span class="st ok">serving</span>' in running
    steady = drawer_of(drawers, "gemma-12b")
    assert '<span class="st info">waiting for capacity</span>' in steady and "· min 1</span>" in steady


def attn_item(attn, text):
    """The one Needs-attention item that contains `text`."""
    at = attn.index(text)
    start = attn.rindex('<div class="alert">', 0, at)
    nxt = attn.find('<div class="alert">', at)
    return attn[start:nxt if nxt != -1 else len(attn)]


def test_infra_draws_a_waking_model_as_in_progress_and_names_the_models_at_zero():
    _, sections = store_sections()
    last, _ = panels(sections)
    attn = last["infra-attn"]
    waking = attn_item(attn, "mistral-7b: waking")
    assert '<span class="stag info">In progress</span>' in waking and "waking from zero · request held" in waking
    capacity = attn_item(attn, "gemma-12b: waiting for capacity")
    assert '<span class="stag info">In progress</span>' in capacity and "InsufficientCapacityError" in capacity
    assert ('Scaled to zero, holding no GPU: <b>phi-4-mini</b>. It starts again on its next request, '
            'which takes a few minutes.</div>') in last["infra-gpu"]

    # Its pod has a node and loads the model: the slot says so.
    gpu = panels(derived(place_mistral))[0]["infra-gpu"]
    assert '<b>mistral-7b</b> · llm-d · waking ' in gpu and gpu.count('class="mchip t-') == 2

    # Past the router's hold both wait with no node launched: warnings (test_dash_states).
    late = panels(derived(later=PAST_THE_HOLD))[0]["infra-attn"]
    assert '<span class="stag warn">Warning</span>' in attn_item(late, "mistral-7b · no node launched in")

    def no_zero(lists):
        lists[LLMD] = {"items": [e for e in items(lists, LLMD) if e["metadata"]["name"] != "phi-4-mini"]}
    assert "Scaled to zero" not in panels(derived(no_zero))[0]["infra-gpu"]

    def no_gpu_node(lists):
        lists[NODES] = {"items": [n for n in items(lists, NODES) if n["metadata"]["name"] != GPU_NODE]}
        lists[CLAIMS] = {"items": []}
    gpu = panels(derived(no_gpu_node))[0]["infra-gpu"]
    assert "No GPU nodes are running, which costs nothing" in gpu and "Scaled to zero, holding no GPU" in gpu


# ---------------------------------------------------------------------------
# Infrastructure view
# ---------------------------------------------------------------------------

def infra_panels(sections):
    out = render(sections)
    return {w["id"]: w["html"] for w in out["written"] if w["id"].startswith("infra-")}


# dcgm-exporter's L4 on the GPU node as today's dcgm source aggregates it (dashboard.dcgm.aggregate).
DCGM_NOW = {"ip-10-10-7-165": {"util": [37], "mem": [92],
                               "gpus": [{"idx": 0, "util": 37, "memUsedMi": 21197, "memTotalMi": 23034}]}}


def as_shared_node(lists):
    """The GPU node as a gpu-shared node: 4 time-sliced GPUs."""
    node = obj(lists, NODES, GPU_NODE)
    node["metadata"]["labels"]["karpenter.sh/nodepool"] = "gpu-shared"
    node["status"]["allocatable"]["nvidia.com/gpu"] = "4"


def test_infra_shows_who_holds_each_gpu_slot_and_what_is_free():
    """One model chip per GPU pod (model, load, $/hr), free slots as one chip;
    the per-GPU cells from the nodes' `gpus`."""
    gpu = infra_panels(derived(inputs={"dcgm": DCGM_NOW}))["infra-gpu"]
    assert '<b class="m-id" style="color:var(--text)">gpu-inference</b> · 1 node · 1 of 1 GPUs in use · none free' in gpu
    assert '<span class="mchip t-vllm"' in gpu and "<b>qwen2-5-3b-instruct</b> · vLLM · 12 req/min" in gpu and "/hr</span>" in gpu
    assert 'class="mchip free"' not in gpu
    assert "util 37% · mem 20.7 / 22.5 GiB" in gpu and 'class="gcell u2"' in gpu

    gpu = infra_panels(derived(as_shared_node))["infra-gpu"]
    assert '<span class="mchip free">3 slices free</span>' in gpu and gpu.count('class="mchip t-') == 1
    assert "1 of 4 slices in use" in gpu and "<b>3 more small models fit</b> here at no extra cost" in gpu


def test_infra_lists_pools_that_have_no_node_with_their_limit():
    _, sections = store_sections()
    pools = infra_panels(sections)["infra-nodepools"]
    row = pools[pools.index(">gpu-shared<"):]
    row = row[:row.index("</tr>")]
    assert "No nodes. Starts one when a model needs it." in row and "0 of 32 slices started" in row
    assert "g4dn, g7, g7e" in row, "the instance families the pool refuses"
    assert ">managed node group<" in pools and "Whole cluster, nodes only" in pools


def empty_cluster(lists):
    """No node, pod, node claim, Karpenter event or self-hosted model."""
    for path in (NODES, PODS, CLAIMS, LLMD, VLLM):
        lists[path] = {"items": []}
    lists[NODECLAIM_EVENTS] = {"items": []}


def test_infra_needs_attention_names_a_node_that_joined_without_its_gpu():
    """The case the release tests hit: Karpenter does not replace such a node."""
    _, sections = store_sections()
    attn = infra_panels(sections)["infra-attn"]
    assert '<span class="stag crit">Problem</span>' in attn and "never became ready" in attn
    assert "kubectl delete nodeclaim gpu-shared-x2bfn" in attn and ">Copy command<" in attn
    # Karpenter's capacity event is part of the wait for capacity (a state, review §4).
    assert "Karpenter: InsufficientCapacityError (trying other types)" in attn, "Karpenter's capacity events"
    assert "Show pool" not in attn and "Open node" not in attn
    assert "Nothing needs attention" in infra_panels(derived(empty_cluster))["infra-attn"]


NEW_NODE = "ip-10-10-40-1.eu-central-1.compute.internal"


def not_ready_node(created):
    """A default-pool node whose kubelet reports Ready False, created at `created`."""
    def change(lists):
        node = copy.deepcopy(obj(lists, NODES, "ip-10-10-9-99.eu-central-1.compute.internal"))
        node["metadata"].update(name=NEW_NODE, creationTimestamp=created)
        node["status"]["conditions"] = [{"type": "Ready", "status": "False", "lastTransitionTime": created}]
        items(lists, NODES).append(node)
    return change


def claim_for_new_node(lists):
    """Its NodeClaim: registered, not initialized yet. The page times claims
    by the browser's clock, so the claim is dated in the future: "just now"."""
    claim = copy.deepcopy(obj(lists, CLAIMS, "default-a1b2c"))
    claim["metadata"].update(name="gpu-shared-new", creationTimestamp="2099-01-01T00:00:00Z")
    claim["metadata"]["labels"]["karpenter.sh/nodepool"] = "gpu-shared"
    claim["status"] = {"nodeName": NEW_NODE, "conditions": [
        {"type": "Launched", "status": "True"}, {"type": "Registered", "status": "True"},
        {"type": "Initialized", "status": "Unknown"}, {"type": "Ready", "status": "Unknown"}]}
    items(lists, CLAIMS).append(claim)


def test_infra_does_not_warn_twice_about_a_node_that_is_still_starting():
    """A new node is NotReady for a minute or two. Its claim already reads "on
    its way"; a second line about it (joining, or a NotReady warning) is
    noise on every scale-up."""
    joined = not_ready_node("2026-11-20T10:00:00Z")          # the recording's now: joining
    starting_s = derived(lambda lists: (joined(lists), claim_for_new_node(lists)))
    attn = infra_panels(starting_s)["infra-attn"]
    assert "is on its way" in attn and "NotReady" not in attn and "ip-10-10-40-1" not in attn

    gone_s = derived(not_ready_node("2026-11-20T09:30:00Z"))   # 30 minutes old, no claim
    attn = infra_panels(gone_s)["infra-attn"]
    assert "ip-10-10-40-1 · NotReady" in attn, "a NotReady node nobody is starting is still a warning"
    assert '<span class="stag crit">Problem</span>' in attn_item(attn, "ip-10-10-40-1 · NotReady")


def test_infra_puts_a_gpu_pool_node_without_a_gpu_under_gpu_nodes():
    _, sections = store_sections()
    node = next(n for n in sections["nodes"] if n["gpu"])
    broken = dict(sections, nodes=[dict(n, gpu=0) if n is node else n for n in sections["nodes"]])
    panels = infra_panels(broken)
    assert node["name"].split(".")[0] in panels["infra-gpu"] and "no GPU reported by this node" in panels["infra-gpu"]
    assert node["name"].split(".")[0] not in panels["infra-platform"]


def test_page_builds_the_same_document_as_data_json():
    """The page maps store sections to its D object as Store.data_json does.
    /data.json also carries every section added since (states, attention,
    nodePools, ...), which the page reads from the store directly."""
    app, sections = store_sections()
    keys = set(render(sections)["keys"])
    assert keys <= set(app.store.data_json()) - {"mts"}
    assert set(app.store.data_json()) - keys - {"mts"} <= set(sections)


def test_page_uses_only_the_versioned_api_and_fonts():
    urls = re.findall(r"\b(?:fetch|EventSource|mutate)\(\s*['\"`]([^'\"`]+)", script())
    assert urls and all(u.startswith(("/api/v1/", "/fonts/")) for u in urls), urls
    assert "/data.json'" not in script() and "'/investigations" not in script()


# ---------------------------------------------------------------------------
# Same origin only
# ---------------------------------------------------------------------------

def test_page_loads_nothing_from_another_origin():
    p = page()
    absolute = r"(?:https?:)?//"
    assert not re.findall(r"<(?:link|script|img|iframe|source|video|audio)\b[^>]*\b(?:src|href)=[\"']?" + absolute, p)
    assert not re.findall(r"url\(\s*[\"']?" + absolute, p)
    assert not re.findall(r"@import\s+(?:url\()?[\"']?" + absolute, p)
    assert not re.findall(r"\b(?:fetch|EventSource|XMLHttpRequest|WebSocket)\s*\(\s*[`\"']" + absolute, p)
    assert "fonts.googleapis.com" not in p and "gstatic" not in p


def test_every_font_the_page_uses_is_shipped():
    fonts = os.path.join(os.path.dirname(HERE), "fonts")
    for url in re.findall(r"url\((/fonts/[^)]+)\)", page()):
        assert os.path.isfile(os.path.join(fonts, url[len("/fonts/"):])), url
    with open(os.path.join(os.path.dirname(HERE), "kustomization.yaml"), encoding="utf-8") as f:
        kust = f.read()
    for name in os.listdir(fonts):
        if name.endswith((".woff2", ".txt")):
            assert f"fonts/{name}" in kust, f"{name} missing from the cluster-dashboard-fonts generator"


def test_models_show_first_token_latency_and_generated_tokens():
    """2026-12-05: the table showed the whole request's latency as "p50 / p95"
    and input plus output tokens as tok/s (Ergo: 51,141 tok/s, 99.5% of it
    OpenCode's re-sent context)."""
    _, sections = store_sections()
    name = sections["models"][0]["name"]
    s = with_model(sections, name, ttftP50=410, ttftP95=980, p50=28636, p95=58184, tps=31.5, inTps=4100.0)
    last, drawers = panels(s)
    r = row(last["models-body"], name)
    assert "410 / 980ms" in r and "28636" not in r and ">31.5<" in r
    assert "first token p50 / p95" in last["models-head"] and ">out tok/s<" in last["models-head"]
    d = drawer_of(drawers, name)
    assert "first token p95" in d and "Output tokens/s" in d and "Input tokens/s" in d
    assert "Whole request p50 / p95" in d and "output tok/$" in d


def test_infra_marks_an_estimated_spot_price_and_a_missing_price():
    _, sections = store_sections()
    gpu_node = next(n for n in sections["nodes"] if n["gpu"])
    est = dict(sections, nodes=[dict(n, priceBasis="spot-estimate") if n is gpu_node else n for n in sections["nodes"]])
    assert 'title="estimate: no Spot price for this zone yet' in infra_panels(est)["infra-gpu"]
    none = dict(sections, nodes=[dict(n, priceBasis="none", hourly=0.0) if n is gpu_node else n for n in sections["nodes"]])
    assert ">no price</span>" in infra_panels(none)["infra-gpu"]


# ---------------------------------------------------------------------------
# Overhaul (dashboard-overhaul-contract.md section 6): the new snapshot fields.
# fixtures/ui_overhaul_sections.json.in: qwen3-8b serving on a g7.2xlarge Spot
# node, qwen3-14b loading on two g6.8xlarge nodes, nova-pro on Bedrock,
# gpt-oss-20b waiting for capacity, one node NotReady (crit), one node at 85%
# memory (warn).
# ---------------------------------------------------------------------------

from ui_fixture import new_sections  # noqa: E402


def scenario(sections, js):
    """Run `js` in the page after the first render; returns (written, out)."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    res = subprocess.run([node, os.path.join(HERE, "ui_render.js"), HTML], check=True, capture_output=True,
                         text=True, timeout=60,
                         input=json.dumps({"sections": sections, "script": js}, default=str))
    out = json.loads(res.stdout)
    return out["written"], out["out"]


def test_new_fields_are_escaped_too():
    bad = hostile(new_sections())
    good = new_sections()
    bad["status"]["sources"] = [dict(x, name=y["name"], state=y["state"])
                                for x, y in zip(bad["status"]["sources"], good["status"]["sources"])]
    for k in ("states", "attention"):
        for x, y in zip(bad[k], good[k]):
            x.update({f: y[f] for f in ("kind", "sev", "since", "budget", "phase", "progress") if f in y})
    for m, y in zip(bad["models"], good["models"]):
        m.update(state=y["state"], tier=y["tier"])
    bad["healthAgent"].update(state="off")
    out = render(bad, [hostile(INVESTIGATION)], search="x-pwn")
    assert_escaped(out["written"])


def test_top_bar_cost_includes_bedrock_and_never_says_zero_approvals():
    last, _ = panels(new_sections())
    assert '<b class="cg">$5.36</b>/hr nodes · +$0.31 Bedrock' in last["top-cost"]
    assert "⏳ 1 loading" in last["top-loading"]
    assert '<span class="cw">⚠ 2</span> needs attention' in last["top-health"]
    assert "approval" not in last["top-health"] and "approval" not in last["top-agent"]


@pytest.mark.parametrize("agent,text,cls", [
    ({"state": "off", "reason": "no Kiro key: create the platform-health-agent-secrets Secret", "pending": 0},
     "Health Agent: off", "off"),
    ({"state": "on", "reason": "", "pending": 0}, "Health Agent: on", "on"),
    ({"state": "stale", "reason": "", "pending": 0}, "Health Agent: stale", "stale"),
    ({"state": "unknown", "reason": "", "pending": 0}, "Health Agent: unknown", "off"),
    ({"state": "on", "reason": "", "pending": 2}, "Health Agent: 2 fixes to approve", "todo"),
    ({"state": "on", "reason": "", "pending": 1}, "Health Agent: 1 fix to approve", "todo"),
])
def test_health_agent_chip_states(agent, text, cls):
    s = dict(new_sections(), healthAgent=dict(agent, updatedAt=0))
    _, out = scenario(s, "__out.html = $('top-agent').innerHTML; __out.display = $('top-agent').style.display;"
                         "__out.title = $('top-agent').title || ''; __out.cls = $('top-agent').className;")
    assert out["html"] == text and out["display"] != "none"
    assert out["cls"] == "pill agent " + cls
    if agent["state"] == "off":
        assert "platform-health-agent-secrets" in out["title"] and "PLATFORM-HEALTH-AGENT.md" in out["title"]


def test_alerts_come_only_from_attention():
    last, _ = panels(new_sections())
    alerts = last["health-alerts"]
    assert "Node ip-10-10-50-9 NotReady for 12 min" in alerts and "is at 85% memory" in alerts
    # A loading model, a model waiting for capacity, Karpenter's ICE event and a
    # Progressing Argo CD app are states, not alerts.
    for word in ("qwen3-14b", "gpt-oss-20b", "GPU capacity", "ArgoCD", "Unhealthy"):
        assert word not in alerts, word
    assert "Node ip-10-10-50-9" in last["ov-health"]
    calm = dict(new_sections(), attention=[])
    last, _ = panels(calm)
    assert "✓ healthy" in last["top-health"] and "qwen3-14b" not in last["health-alerts"]


def test_states_are_pills_with_elapsed_budget_and_phase():
    last, _ = panels(new_sections())
    st = last["health-states"]
    assert "loading 4m / 10m · weights 60%" in st
    assert "waiting for capacity 4m / 10m" in st and "syncing 4m / 15m" in st
    row_ = row(last["models-body"], "qwen3-14b")
    assert '<span class="st info">loading</span>' in row_ and "4m / 10m · weights 60%" in row_
    assert '<span class="st info">waiting for capacity</span>' in row(last["models-body"], "gpt-oss-20b")
    assert '<span class="st ok">serving</span>' in row(last["models-body"], "qwen3-8b")


def test_models_table_placement_latency_source_and_dash_for_unknown():
    last, _ = panels(new_sections())
    body = last["models-body"]
    r8 = row(body, "qwen3-8b")
    assert "g7.2xlarge · RTX PRO 4500 · Spot" in r8 and "59 / 78ms" in r8 and ">vLLM<" in r8
    assert "2× g6.8xlarge · L4 · on-demand" in row(body, "qwen3-14b")
    assert ">LiteLLM<" in row(body, "nova-pro") and "Bedrock" in row(body, "nova-pro")
    r14 = row(body, "qwen3-14b")
    assert '<td class="num">0%</td>' not in r14 and '<td class="num">—</td>' in r14
    tabs = last["model-tabs"]
    # every serving tier keeps its tab (vLLM vs llm-d stays visible); an empty one is dimmed
    assert "Fine-tuned" not in tabs and ">Multi-node<" in tabs and ">Bedrock<" in tabs
    assert 'class="tab  empty" data-tab="llm-d"' in tabs and 'data-tab="vllm"' in tabs and 'empty" data-tab="vllm"' not in tabs
    assert "Fine-tuned" not in page()


def test_null_numbers_render_as_a_dash():
    s = new_sections()
    for m in s["models"]:
        if m["name"] == "qwen3-8b":
            m.update(rpm=None, rpmNow=None, tps=None, errPct=None, ttftP50=None, ttftP95=None, costHr=None)
    s["cost"] = {}
    last, _ = panels(s)
    r = row(last["models-body"], "qwen3-8b")
    assert '<td class="num">0</td>' not in r and '<td class="num">0%</td>' not in r and "$0.00" not in r
    assert "$0.00" not in last["top-cost"]


def test_infra_gpu_rows_are_compact_with_cpu_ram_and_per_gpu_cells():
    gpu = infra_panels(new_sections())["infra-gpu"]
    assert 'class="gs used"' not in gpu and "min-height:50px" not in page()
    assert "CPU 0.2 / 8 vCPU" in gpu and "RAM 9.8 / 30.7 GiB" in gpu and "mem 27.3 / 31.4 GiB" in gpu
    assert 'class="gcell' in gpu and "util 97%" in gpu
    assert "<b>qwen3-8b</b> · vLLM · 119 req/min" in gpu
    # The NotReady node stays in the list (and in cost).
    assert "ip-10-10-50-9" in gpu and "NotReady" in gpu


def test_infra_draws_a_multi_node_group_as_one_block():
    """Infrastructure lists nodes: a group's rows start with the node like every
    other row (role as a tag after it), and the model is one chip on the right
    for the whole group (2026-12-07: the model led the group's rows)."""
    gpu = infra_panels(new_sections())["infra-gpu"]
    block = gpu[gpu.index('class="ggroup"'):]
    rows = block[:block.index('class="gg-model"')]
    chip = block[block.index('class="gg-model"'):]
    chip = chip[:chip.index("</span></span></div>")]
    assert rows.index('class="nlink"') < rows.index("leader"), "the node leads, its role follows"
    assert "leader" in rows and "worker 1" in rows
    assert rows.index("ip-10-10-10-125") < rows.index("ip-10-10-11-77"), "leader first"
    assert 'class="gn-chips"' not in rows, "no per-row model chip inside a group"
    for part in ("qwen3-14b", "vLLM multi-node", "PP2 × TP1", "EFA", "2 nodes", "$4.03/hr", "loading"):
        assert part in chip, part
    assert block.count('class="gg-model"') == 1


def test_overview_kpis_and_server_activity():
    last, _ = panels(new_sections())
    k = last["kpis"]
    assert "Traffic" in k and "now" in k and "5-min avg" in k
    assert ">1 / 4<" in k and "avg 32% · max 97%" in k
    assert "$5.67" in k
    assert "qwen3-8b loading → serving (7m04s)" in last["ov-feed"] and "UTC" in last["ov-feed"]
    assert "GPU utilization" not in page(), "the Overview GPU card repeats Infrastructure"


def test_teams_empty_state_points_at_platformctl():
    last, _ = panels(new_sections())
    assert "./platformctl onboard-team" in last["teams-grid"] and "create an AITeam" not in last["teams-grid"]


def test_health_view_agent_card_and_compact_argo_grid():
    last, _ = panels(new_sections())
    assert '<div class="ag-state off">off</div>' in last["health-agent"]
    assert "platform-health-agent-secrets" in last["health-agent"]
    assert "<h3>Health Agent</h3>" in page()
    argo = last["argo-sync"]
    assert "14 healthy" in argo and "models-inference" in argo and argo.count("argo-chip") >= 1


def test_cost_headline_includes_bedrock():
    last, _ = panels(new_sections())
    k = last["cost-kpis"]
    assert "$5.67" in k and "Bedrock $0.31" in k


# ---------------------------------------------------------------------------
# Log viewer and drawer patching
# ---------------------------------------------------------------------------

def test_log_lines_are_appended_by_seq():
    _, out = scenario(new_sections(), """
      const e = (seq, lines) => ({seq, lines});
      __out.first = logNew(null, e(5, ['a', 'b', 'c']));
      __out.same = logNew(5, e(5, ['a', 'b', 'c']));
      __out.two = logNew(5, e(7, ['b', 'c', 'd', 'e']));
      __out.gap = logNew(5, e(50, ['x', 'y']));
      __out.restart = logNew(50, e(3, ['p', 'q', 'r']));
      __out.cr = logText('Loading  10%\\rLoading  60%\\rLoading 100%');
      __out.obj = logText({text: 'long', full: true});
    """)
    assert out["first"] == {"reset": True, "lines": ["a", "b", "c"]}
    assert out["same"] == {"reset": False, "lines": []}
    assert out["two"] == {"reset": False, "lines": ["d", "e"]}
    assert out["gap"]["reset"] is True and out["restart"]["reset"] is True
    assert out["cr"] == "Loading 100%" and out["obj"] == "long"


def test_drawer_is_patched_and_the_log_follows_the_bottom():
    s = new_sections()
    lines = s["logs"]["qwen3-14b-mn-0"]["lines"]
    js = """
      openModel('qwen3-14b');
      const body = $('dm-log-body');
      __out.opened = written.some((w) => w.id === 'drawer');
      body.scrollHeight = 500; body.clientHeight = 180; body.scrollTop = 320;
      written.length = 0;
      __step({logs: {'qwen3-14b-mn-0': {seq: 214, phase: 'weights', lines: LINES.concat(['L213', 'L214'])}}});
      __out.follow = {top: body.scrollTop, writes: written.map((w) => [w.id, w.op || 'set'])};
      body.scrollHeight = 600; body.scrollTop = 0;
      written.length = 0;
      __step({logs: {'qwen3-14b-mn-0': {seq: 217, phase: 'compile', lines: LINES.concat(['L213', 'L214', 'L215', 'L216', 'L217'])}}});
      __out.frozen = {top: body.scrollTop, btn: $('dm-log-new').innerHTML, hidden: $('dm-log-new').hidden,
                      phase: $('dm-log-phase').innerHTML, writes: written.map((w) => [w.id, w.op || 'set'])};
      written.length = 0;
      __step({teams: []});
      __out.quiet = written.map((w) => w.id);
    """.replace("LINES", json.dumps(lines))
    written, out = scenario(s, js)
    assert out["opened"]
    assert ["drawer", "set"] not in out["follow"]["writes"], "the drawer is not rebuilt"
    assert ["dm-log-body", "append"] in out["follow"]["writes"]
    assert ["dm-log-body", "set"] not in out["follow"]["writes"], "the log element is kept"
    assert out["follow"]["top"] == 500, "at the bottom: follows"
    assert out["frozen"]["top"] == 0, "scrolled up: stays"
    assert "▼ 3 new lines" in out["frozen"]["btn"] and out["frozen"]["hidden"] is False
    assert "compil" in out["frozen"]["phase"].lower()
    assert ["drawer", "set"] not in out["frozen"]["writes"]
    for panel in ("drawer", "dm-log-body", "dm-config", "dm-deploy", "health-alerts", "health-states"):
        assert panel not in out["quiet"], f"{panel} rewritten although nothing changed"


def test_loading_model_drawer_mutes_probe_failures_and_shows_group_members():
    _, drawers = panels(new_sections())
    d = drawer_of(drawers, "qwen3-14b")
    assert "leader" in d and "worker 1" in d and "ip-10-10-10-125" in d
    assert 'class="ev muted"' in d and "Unhealthy" in d, "probe failures while loading are muted"
    assert "GPU capacity" not in d
    assert "last load took 7m04s" in drawer_of(drawers, "qwen3-8b")
    assert "GPU capacity" in drawer_of(drawers, "gpt-oss-20b"), "waiting for capacity: the box shows"


def test_unknown_traffic_and_spend_are_a_dash_not_zero():
    """Found on bench (2026-12-07): before LiteLLM's first answer the
    backend reports it stale with no lastSuccess and every model's rpm as
    null; the page read Traffic "0", spend today "$0.00" and "as of —"."""
    s = new_sections()
    for x in s["status"]["sources"]:
        if x["name"] in ("litellm-api", "litellm-metrics"):
            x.update(state="stale", lastSuccess=None, detail="waiting for the first successful run")
    for m in s["models"]:
        m.update(rpm=None, rpmNow=None, tps=None)
    last, drawers = panels(s)
    traffic = last["kpis"][last["kpis"].index("Traffic"):]
    assert '<div class="kpi-val">—</div>' in traffic[:300] and "metrics unavailable" in traffic[:400]
    spend = last["cost-kpis"][last["cost-kpis"].index("LiteLLM spend today"):]
    assert "$0.00" not in spend[:200] and "—" in spend[:200]
    assert "as of —" not in last["teams-grid"] and "no data yet: waiting for the first successful run" in last["teams-grid"]


def test_a_single_efa_device_is_singular():
    _, drawers = panels(derived(add_one_efa_group))
    assert "EFA, 1 device per node" in drawer_of(drawers, "big")


def add_one_efa_group(lists):
    from test_dash_multinode import add_group
    add_group(lists)
    lists[MULTINODE]["items"][0]["spec"]["efaPerNode"] = 1
