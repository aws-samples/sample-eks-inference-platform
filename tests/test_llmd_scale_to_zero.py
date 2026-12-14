"""LLMDEndpoint scale to zero (minReplicas 0).

What has to hold, without a cluster:
  * the schema keeps minReplicas default 1 and allows 0 (opt-in per model);
  * a model with minReplicas >= 1 gets byte-for-byte the router config it had,
    so its router (EPP) does not restart on upgrade;
  * a model with minReplicas 0 gets llm-d flow control, holding requests for
    coldStartTimeoutSeconds while no replica runs;
  * KEDA sizes the pool on the router's in-flight + held requests (not vLLM's
    queue), wakes it on the same signal or LiteLLM's request rate, and stops
    it after scaleToZeroAfterSeconds;
  * the autoscaling Prometheus scrapes the router with a bearer token and
    has only `get /metrics` cluster-wide for that;
  * litellm-sync gives a scale-to-zero model a timeout that covers the hold;
  * the load balancer in front of LiteLLM does not close a held request first.
"""

import os
import re

import pytest
import yaml

from test_litellm_metrics_scrape import assert_revision_follows_config
from test_litellm_sync_delete import sync  # noqa: F401 - module fixture (stubs kubernetes)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RGD = os.path.join(REPO_ROOT, "platform/config/kro/llmd-endpoint.yaml")
PROM = os.path.join(REPO_ROOT, "platform/config/autoscaling-prometheus.yaml")
INGRESS = os.path.join(REPO_ROOT, "platform/config/ingress.yaml")
DASHBOARD = os.path.join(REPO_ROOT, "platform/services/cluster-dashboard/manifests.yaml")
ALB_GROUP = "alb.ingress.kubernetes.io/group.name"
ALB_ATTRIBUTES = "alb.ingress.kubernetes.io/load-balancer-attributes"
ALB_IDLE_TIMEOUT_MAX_SEC = 4000   # the most an Application Load Balancer accepts

# The router config text of v2026.12.0 (weights left as kro expressions). A
# minReplicas >= 1 model must render exactly this, or every router restarts.
BASELINE_ROUTER_CONFIG = """apiVersion: llm-d.ai/v1alpha1
kind: EndpointPickerConfig
plugins:
- type: queue-scorer
- type: kv-cache-utilization-scorer
- type: prefix-cache-scorer
- type: no-hit-lru-scorer
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: queue-scorer
    weight: ${string(schema.spec.routingProfile == 'throughput' ? 3 : (schema.spec.routingProfile == 'latency' ? 4 : (schema.spec.routingProfile == 'prefix' ? 1 : 2)))}
  - pluginRef: kv-cache-utilization-scorer
    weight: ${string(schema.spec.routingProfile == 'latency' ? 1 : (schema.spec.routingProfile == 'balanced' ? 2 : 3))}
  - pluginRef: prefix-cache-scorer
    weight: ${string(schema.spec.routingProfile == 'prefix' ? 4 : (schema.spec.routingProfile == 'throughput' ? 1 : (schema.spec.routingProfile == 'latency' ? 2 : 3)))}
  - pluginRef: no-hit-lru-scorer
    weight: ${string((schema.spec.routingProfile == 'prefix' || schema.spec.routingProfile == 'latency') ? 1 : 2)}
"""

# Revision on the autoscaling Prometheus pod template -> hash of the scrape
# config it stands for (test_litellm_metrics_scrape.config_hash). A change to
# the scrape config needs a new revision: add a line here, never edit one.
PROMETHEUS_CONFIG_REVISIONS = {
    "1": "9c95428e157b94c7e306fd4dcdc2bc6aeee078d7e745e08976973d3802b7256a",   # router (llmd-epp) job added
    "2": "731b245631d7ebe1bff5017a9548f9a7be6bc5457a32b12390bf5b9f79604915",   # every LiteLLM pod is a target
}

FLOW_CONTROL_RX = re.compile(
    r'^\$\{schema\.spec\.minReplicas == 0 \? (".*") \+ string\(schema\.spec\.coldStartTimeoutSeconds\) \+ (".*") : ""\}$')


@pytest.fixture(scope="module")
def rgd():
    with open(RGD, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _resource(rgd, rid):
    return next(r for r in rgd["spec"]["resources"] if r["id"] == rid)


def _router_config(rgd) -> str:
    epp = _resource(rgd, "routerapp")["template"]["spec"]["source"]["helm"]["valuesObject"]["router"]["epp"]
    return epp["pluginsCustomConfig"][epp["pluginsConfigFile"]]


def _render_config(text: str, min_replicas: int, cold_start: int) -> str:
    """What kro makes of the config text: the last line is the flow-control
    expression; everything before it is kept as is."""
    head, last = text.rsplit("\n", 1)
    m = FLOW_CONTROL_RX.match(last)
    assert m, f"last line of the router config is not the flow-control expression: {last!r}"
    tail = (yaml.safe_load(m.group(1)) + str(cold_start) + yaml.safe_load(m.group(2))) if min_replicas == 0 else ""
    return head + "\n" + tail


def _parse_config(rendered: str) -> dict:
    return yaml.safe_load(re.sub(r"\$\{string\(.*\)\}", "1", rendered))


class TestSchema:
    def test_min_replicas_defaults_to_one_and_allows_zero(self, rgd):
        assert rgd["spec"]["schema"]["spec"]["minReplicas"].replace(" ", "") == "integer|default=1minimum=0"

    @pytest.mark.parametrize("field,default", [
        ("targetInflight", 16), ("scaleToZeroAfterSeconds", 600), ("coldStartTimeoutSeconds", 600)])
    def test_new_fields_have_defaults(self, rgd, field, default):
        assert f"default={default}" in rgd["spec"]["schema"]["spec"][field].replace(" ", "")

    def test_cold_start_stays_under_the_router_proxy_timeout(self, rgd):
        # The chart's Envoy gives up on the EPP after message_timeout 1000s.
        m = re.search(r"maximum=(\d+)", rgd["spec"]["schema"]["spec"]["coldStartTimeoutSeconds"])
        assert m and int(m.group(1)) < 1000

    def test_deprecated_fields_are_kept(self, rgd):
        # kro refuses to drop a schema field in place.
        for field in ("replicas", "targetQueueDepth"):
            assert field in rgd["spec"]["schema"]["spec"]

    def test_idle_model_reads_as_ready(self, rgd):
        status = rgd["spec"]["schema"]["status"]
        assert "spec.?replicas.orValue(1) == 0" in status["ready"]
        assert "scaledToZero" in status
        ready_when = _resource(rgd, "vllmdeployment")["readyWhen"][0]
        assert "spec.?replicas.orValue(1) == 0" in ready_when


class TestRouterConfig:
    def test_unchanged_for_models_that_do_not_scale_to_zero(self, rgd):
        assert _render_config(_router_config(rgd), 1, 600) == BASELINE_ROUTER_CONFIG

    def test_scale_to_zero_turns_on_flow_control(self, rgd):
        cfg = _parse_config(_render_config(_router_config(rgd), 0, 420))
        assert cfg["featureGates"] == ["flowControl"]
        assert cfg["flowControl"]["noEndpointRequestTTL"] == "420s"
        assert cfg["flowControl"]["defaultRequestTTL"] == "0s"
        assert cfg["flowControl"]["maxBytes"] == "1Gi"
        # the scorers are still there
        assert [p["type"] for p in cfg["plugins"]] == [
            "queue-scorer", "kv-cache-utilization-scorer", "prefix-cache-scorer", "no-hit-lru-scorer"]

    def test_chart_renders_the_scale_to_zero_config(self, rgd, tmp_path):
        """The llm-d chart accepts the values. Pulls the chart, so it runs only
        with HELM_CHART_TESTS=1 (`make check` stays offline)."""
        import shutil
        import subprocess
        if os.environ.get("HELM_CHART_TESTS") != "1" or not shutil.which("helm"):
            pytest.skip("set HELM_CHART_TESTS=1 (needs helm and network)")
        app = _resource(rgd, "routerapp")["template"]["spec"]["source"]
        import copy
        values = copy.deepcopy(app["helm"]["valuesObject"])      # the fixture is shared by the module
        epp = values["router"]["epp"]
        epp["pluginsCustomConfig"] = {
            epp["pluginsConfigFile"]: re.sub(r"\$\{string\(.*\)\}", "1",
                                             _render_config(_router_config(rgd), 0, 600))}
        epp["podAnnotations"] = {"karpenter.sh/do-not-disrupt": "true"}     # what kro renders for minReplicas 0
        values["router"]["modelServers"]["matchLabels"] = {"llm-d.ai/pool": "demo"}
        vf = tmp_path / "values.yaml"
        vf.write_text(yaml.safe_dump(values))
        version = rgd["spec"]["schema"]["spec"]["routerChartVersion"].split("default=")[1].split()[0]
        r = subprocess.run(["helm", "template", "demo", f"oci://{app['repoURL']}/{app['chart']}",
                            "--version", version, "-f", str(vf)], capture_output=True, text=True, timeout=120)
        if r.returncode != 0 and ("dial tcp" in r.stderr or "no such host" in r.stderr):
            pytest.skip("chart registry unreachable")
        assert r.returncode == 0, r.stderr
        cms = [d for d in yaml.safe_load_all(r.stdout) if d and d.get("kind") == "ConfigMap"
               and epp["pluginsConfigFile"] in (d.get("data") or {})]
        assert cms, "no ConfigMap carries the plugins config"
        assert "noEndpointRequestTTL: 600s" in cms[0]["data"][epp["pluginsConfigFile"]]
        pods = [d["spec"]["template"]["metadata"].get("annotations") or {} for d in yaml.safe_load_all(r.stdout)
                if d and d.get("kind") == "Deployment"]
        assert any(a.get("karpenter.sh/do-not-disrupt") == "true" for a in pods), "the router pod is not protected"


class TestScaledObject:
    @pytest.fixture(scope="class")
    def so(self, rgd):
        return _resource(rgd, "scaledobject")["template"]["spec"]

    def test_scale_to_zero_timing_comes_from_the_schema(self, so):
        assert so["minReplicaCount"] == "${schema.spec.minReplicas}"
        assert so["cooldownPeriod"] == "${schema.spec.scaleToZeroAfterSeconds}"
        assert so["initialCooldownPeriod"] == "${schema.spec.scaleToZeroAfterSeconds}"

    def test_scales_on_router_demand_not_vllm_queue(self, so):
        queries = [t["metadata"]["query"] for t in so["triggers"]]
        assert not any("vllm:num_requests_waiting" in q for q in queries)
        demand = next(t for t in so["triggers"] if "llm_d_epp_request_running" in t["metadata"]["query"])
        q = demand["metadata"]["query"]
        assert 'llm_d_epp_flow_control_queue_size{pool="${schema.metadata.name}"}' in q
        assert 'llm_d_epp_request_running{pool="${schema.metadata.name}"}' in q
        assert q.count("or vector(0)") == 2   # either metric may be absent
        assert demand["metadata"]["threshold"] == "${string(schema.spec.targetInflight)}"
        assert demand["metadata"]["activationThreshold"] == "0"

    def test_litellm_request_rate_still_wakes_the_pool(self, so):
        wake = next(t for t in so["triggers"] if "litellm_proxy_total_requests_metric_total" in t["metadata"]["query"])
        assert wake["metadata"]["activationThreshold"] == "0"


class TestPrometheus:
    @pytest.fixture(scope="class")
    def docs(self):
        with open(PROM, encoding="utf-8") as fh:
            return list(yaml.safe_load_all(fh))

    def test_router_job_sends_its_service_account_token(self, docs):
        cm = next(d for d in docs if d["kind"] == "ConfigMap")
        job = next(j for j in yaml.safe_load(cm["data"]["prometheus.yml"])["scrape_configs"]
                   if j["job_name"] == "llmd-epp")
        assert job["authorization"] == {"type": "Bearer",
                                        "credentials_file": "/var/run/secrets/kubernetes.io/serviceaccount/token"}
        pool = next(r for r in job["relabel_configs"] if r.get("target_label") == "pool")
        assert re.fullmatch(pool["regex"], "qwen2-0-5b-instruct-epp").group(1) == "qwen2-0-5b-instruct"

    def test_pod_restarts_when_the_scrape_config_changes(self, docs):
        """Prometheus reads prometheus.yml at start, and nothing reloads it: a
        changed ConfigMap alone left the old scrape jobs running (no llmd-epp
        series, the KEDA query read 0, llm-d models stopped scaling out)."""
        cm = next(d for d in docs if d["kind"] == "ConfigMap")
        deploy = next(d for d in docs if d["kind"] == "Deployment")
        mounted = [v["configMap"]["name"] for v in deploy["spec"]["template"]["spec"]["volumes"] if "configMap" in v]
        assert mounted == [cm["metadata"]["name"]]
        assert_revision_follows_config(PROMETHEUS_CONFIG_REVISIONS, deploy, cm["data"]["prometheus.yml"])

    def test_lifecycle_api_is_off(self, docs):
        """--web.enable-lifecycle lets any pod that reaches :9090 stop or reload
        Prometheus (POST /-/quit, /-/reload). Nothing in the platform calls it."""
        deploy = next(d for d in docs if d["kind"] == "Deployment")
        args = deploy["spec"]["template"]["spec"]["containers"][0]["args"]
        assert "--web.enable-lifecycle" not in args
        assert "--config.file=/etc/prometheus/prometheus.yml" in args

    def test_cluster_wide_grant_is_only_get_metrics(self, docs):
        role = next(d for d in docs if d["kind"] == "ClusterRole")
        assert role["rules"] == [{"nonResourceURLs": ["/metrics"], "verbs": ["get"]}]
        binding = next(d for d in docs if d["kind"] == "ClusterRoleBinding")
        assert binding["subjects"] == [{"kind": "ServiceAccount", "name": "autoscaling-prometheus",
                                        "namespace": "inference"}]
        assert binding["roleRef"]["name"] == role["metadata"]["name"]


def _llmd(spec):
    return {"metadata": {"name": "m", "namespace": "inference"}, "spec": {"model": "org/m", **spec}}


class TestLiteLLMSync:
    def test_scale_to_zero_model_gets_a_cold_start_timeout(self, sync):  # noqa: F811
        p = sync._litellm_params_for("llmdendpoints", _llmd({"minReplicas": 0, "coldStartTimeoutSeconds": 300}))
        assert p["timeout"] == 300 + sync.COLD_START_ANSWER_SEC
        assert p["num_retries"] == 1

    @pytest.mark.parametrize("plural,spec", [
        ("llmdendpoints", {"minReplicas": 1}),
        ("llmdendpoints", {}),
        ("vllmendpoints", {"minReplicas": 0}),
        ("llmddisaggendpoints", {"minReplicas": 0}),
    ])
    def test_other_models_keep_the_global_timeout(self, sync, plural, spec):  # noqa: F811
        p = sync._litellm_params_for(plural, _llmd(spec))
        assert "timeout" not in p and "num_retries" not in p

    @pytest.mark.parametrize("current,desired,drift", [
        ({}, {}, False),
        ({"timeout": 720.0, "num_retries": 1}, {"timeout": 720, "num_retries": 1}, False),
        ({"timeout": "720", "num_retries": "1"}, {"timeout": 720, "num_retries": 1}, False),
        ({}, {"timeout": 720, "num_retries": 1}, True),      # turned to scale to zero
        ({"timeout": 720.0, "num_retries": 1}, {}, True),    # turned back
        ({"timeout": 720.0, "num_retries": 1}, {"timeout": 420, "num_retries": 1}, True),
    ])
    def test_timeout_changes_count_as_drift(self, sync, current, desired, drift):  # noqa: F811
        base = {"model": "openai/org/m", "api_base": "http://m-epp.inference.svc.cluster.local:80/v1"}
        assert sync._params_drifted({**base, **current}, {**base, **desired}) is drift

    @pytest.mark.parametrize("current,drift", [
        ({"aws_bedrock_runtime_endpoint": "https://bedrock-runtime.eu-west-1.amazonaws.com"}, True),
        ({"aws_bedrock_runtime_endpoint": ""}, False),
        ({"input_cost_per_token": 0.000001}, True),
        ({"input_cost_per_token": 0.0}, False),
        ({"output_cost_per_token": "0"}, False),
    ])
    def test_removing_an_optional_bedrock_setting_is_drift(self, sync, current, drift):  # noqa: F811
        base = {"model": "bedrock/amazon.nova-lite-v1:0"}
        assert sync._params_drifted({**base, **current}, base) is drift


def _group_ingresses(path: str, group: str = "ai-platform") -> list:
    with open(path, encoding="utf-8") as fh:
        return [d for d in yaml.safe_load_all(fh) if d and d.get("kind") == "Ingress"
                and d["metadata"].get("annotations", {}).get(ALB_GROUP) == group]


def _alb_attributes(value: str) -> dict:
    return dict(kv.strip().split("=", 1) for kv in value.split(",") if kv.strip())


class TestLoadBalancerIdleTimeout:
    """The ingresses of the group share one ALB. Its idle timeout (AWS default
    60 s) closes a connection on which no byte moves, which is what a request
    held by the router during a cold start looks like: the client got a 504
    after a minute although the model was starting."""

    @pytest.fixture(scope="class")
    def attributes(self):
        ings = _group_ingresses(INGRESS)
        assert len(ings) == 3
        values = {i["metadata"]["name"]: i["metadata"]["annotations"].get(ALB_ATTRIBUTES) for i in ings}
        # an attribute with two values across the group stops the controller
        assert None not in values.values() and len(set(values.values())) == 1, values
        return next(iter(values.values()))

    def test_idle_timeout_covers_the_longest_hold(self, attributes, rgd, sync):  # noqa: F811
        longest_hold = int(re.search(r"maximum=(\d+)", rgd["spec"]["schema"]["spec"]["coldStartTimeoutSeconds"]).group(1))
        idle = int(_alb_attributes(attributes)["idle_timeout.timeout_seconds"])
        # LiteLLM waits for the hold plus the answer (litellm-sync sets that timeout)
        assert idle >= longest_hold + sync.COLD_START_ANSWER_SEC
        assert idle <= ALB_IDLE_TIMEOUT_MAX_SEC

    def test_dashboard_ingress_does_not_set_another_value(self, attributes):
        """It joins the same ALB from another file; no value is fine (the
        controller merges the attributes of the group), a different one is not."""
        dashboard = _group_ingresses(DASHBOARD)
        assert len(dashboard) == 1
        theirs = _alb_attributes(dashboard[0]["metadata"]["annotations"].get(ALB_ATTRIBUTES) or "")
        ours = _alb_attributes(attributes)
        assert {k: v for k, v in theirs.items() if k in ours and ours[k] != v} == {}


# --------------------------------------------------------------------------- #
# platformctl new-model --min-replicas
# --------------------------------------------------------------------------- #

class _Model:
    model_id = "Qwen/Qwen2-0.5B-Instruct"
    params = 0.5e9
    architecture = "Qwen2ForCausalLM"
    checkpoint_quant = ""
    checkpoint_quant_method = ""
    checkpoint_bytes = 0


class _Vram:
    weights_gb = 1.0


class _Best:
    total_gpus = 1
    tp_degree = 1
    pp_degree = 1
    per_gpu_need_gb = 4.0
    shared_eligible = False


def _args(**kw):
    import argparse
    base = dict(seq=2048, instance_type=None, worker_memory=None, extra_arg=None, tool_call_parser=None,
                workload=None, tier="llm-d", min_replicas=None, users=4, quant="bf16", kv_quant="fp16")
    base.update(kw)
    return argparse.Namespace(**base)


def _llmd_spec(args):
    from recommend_instance import render
    kind = render.resolve_kind(render.pick_tier(args, _Best(), None), args, None)
    _name, _path, body, _msg = render.build_endpoint_yaml(kind, _Model(), _Vram(), _Best(), args, None)
    doc = yaml.safe_load(body)
    return doc["kind"], doc["spec"]


class TestNewModelMinReplicas:
    def test_default_keeps_one_replica(self):
        kind, spec = _llmd_spec(_args())
        assert kind == "LLMDEndpoint"
        assert spec["minReplicas"] == 1 and spec["targetInflight"] == 16
        assert "targetQueueDepth" not in spec and "scaleToZeroAfterSeconds" not in spec

    def test_zero_writes_the_scale_to_zero_settings(self):
        _kind, spec = _llmd_spec(_args(min_replicas=0))
        assert spec["minReplicas"] == 0
        # never under the 600 s default, and at least the model's cold start (whole minutes)
        assert spec["scaleToZeroAfterSeconds"] >= 600 and spec["scaleToZeroAfterSeconds"] % 60 == 0
        # sized from the model's expected cold start, within the router's limits
        assert 600 <= spec["coldStartTimeoutSeconds"] <= 900 and spec["coldStartTimeoutSeconds"] % 30 == 0
        assert spec["maxReplicas"] >= 1

    def test_min_replicas_picks_the_llm_d_tier(self):
        kind, spec = _llmd_spec(_args(tier="auto", min_replicas=0))
        assert kind == "LLMDEndpoint" and spec["minReplicas"] == 0

    def test_max_is_never_below_min(self):
        _kind, spec = _llmd_spec(_args(min_replicas=5))
        assert spec["minReplicas"] == 5 and spec["maxReplicas"] >= 5

    @pytest.mark.parametrize("argv", [
        ["org/m", "--min-replicas", "-1"],
        ["org/m", "--min-replicas", "0", "--tier", "vllm"],
        ["org/m", "--min-replicas", "0", "--tier", "llm-d-disagg"],
    ])
    def test_cli_rejects_min_replicas_where_it_cannot_apply(self, argv):
        from recommend_instance import cli
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == 2


class TestRouterStaysPut:
    """A model at zero is woken through its router: the router holds the
    request while the model starts. The model's pods carry
    karpenter.sh/do-not-disrupt; the router (one EPP + Envoy pod on the CPU
    pool) did not. E2E fresh / self-managed (2026-12-14): Karpenter was
    consolidating the CPU pool when the wake-up chat arrived (it terminated
    three default-pool nodes between 12:45:20 and 12:47:24, CloudTrail), the
    router was not running, and LiteLLM answered "Connection error" after 5 s;
    the router's metrics were missing from Prometheus at that moment while
    LiteLLM's were there. The router of a model that scales to zero is not
    moved by consolidation now; other routers are unchanged (no restart)."""

    def _annotations(self, rgd):
        epp = _resource(rgd, "routerapp")["template"]["spec"]["source"]["helm"]["valuesObject"]["router"]["epp"]
        return epp.get("podAnnotations")

    def test_the_router_of_a_model_that_scales_to_zero_is_not_disrupted(self, rgd):
        assert self._annotations(rgd) == ('${schema.spec.minReplicas == 0 ? dyn({"karpenter.sh/do-not-disrupt": "true"})'
                                          ' : dyn({})}')

    def test_the_model_pods_keep_theirs(self, rgd):
        pod = _resource(rgd, "vllmdeployment")["template"]["spec"]["template"]["metadata"]
        assert pod["annotations"]["karpenter.sh/do-not-disrupt"] == "true"
