"""Demo: llm-d prefix-cache routing vs round robin (ops/demos/).

Offline checks of what the demo creates in the cluster, of the reports it
writes and of the comparison it shows. The live run is documented in docs/demos/prefix-cache-routing.md.
"""

import importlib
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ops/demos"))

bench = importlib.import_module("prefix_cache_bench")
report = importlib.import_module("prefix_cache_report")


def _cfg(**kw):
    base = dict(served_model="Qwen/Qwen3-8B", url=bench.target_url("support-assistant", "router"),
                out_dir="/results/r/router", rates=[1.0, 2.0], stage_seconds=60, groups=8, users_per_group=6,
                prefix_len=6000, question_len=150, output_len=150, seed=7)
    base.update(kw)
    return bench.bench_config(**base)


class TestWorkload:
    def test_is_the_shared_prefix_multi_turn_chat_profile(self):
        cfg = _cfg()
        sp = cfg["data"]["shared_prefix"]
        assert cfg["data"]["type"] == "shared_prefix" and sp["enable_multi_turn_chat"] is True
        assert (sp["num_groups"], sp["num_prompts_per_group"], sp["system_prompt_len"]) == (8, 6, 6000)
        assert cfg["load"]["stages"] == [{"rate": 1.0, "duration": 60}, {"rate": 2.0, "duration": 60}]
        assert cfg["load"]["base_seed"] == 7 and cfg["api"] == {"type": "completion", "streaming": True}
        assert cfg["server"]["model_name"] == cfg["tokenizer"]["pretrained_model_name_or_path"] == "Qwen/Qwen3-8B"

    def test_longest_conversation_fits_the_documented_context(self):
        d = bench.DEFAULTS
        requests = sum(float(r) for r in d["rates"].split(",")) * d["stage_seconds"]
        turns = requests / (d["groups"] * d["users_per_group"])
        longest = d["prefix_len"] + turns * (d["question_len"] + d["output_len"])
        assert longest < 16384 * 0.8, longest   # maxModelLen in the runbook, with headroom

    def test_targets_reach_the_same_pods_two_ways(self):
        assert bench.target_url("m", "router") == "http://m-epp.inference.svc.cluster.local:80"
        assert bench.target_url("m", "direct") == "http://m-direct.inference.svc.cluster.local:8000"
        svc = bench.direct_service("m")
        assert svc["metadata"]["namespace"] == "inference"
        assert svc["spec"]["selector"] == {"llm-d.ai/pool": "m"}
        assert svc["spec"].get("type", "ClusterIP") == "ClusterIP"
        assert svc["spec"]["ports"][0]["port"] == 8000


class TestExposure:
    def test_nothing_is_exposed_outside_the_cluster(self):
        objs = [*bench.base_objects(), bench.direct_service("m"),
                bench.bench_job(name="j", config_map="j", env={"A": 1})]
        assert not [o for o in objs if o["kind"] in ("Ingress", "Gateway", "HTTPRoute")]
        assert not [o for o in objs if o["kind"] == "Service" and o["spec"].get("type", "ClusterIP") != "ClusterIP"]

    def test_runs_no_long_lived_pod_only_the_benchmark_jobs(self):
        objs = [*bench.base_objects(), bench.direct_service("m"),
                bench.bench_job(name="j", config_map="j", env={"A": 1})]
        assert sorted(o["kind"] for o in objs) == ["Job", "Namespace", "PersistentVolumeClaim", "Service"]
        images = {c["image"] for o in objs if o["kind"] == "Job"
                  for c in o["spec"]["template"]["spec"]["containers"]}
        assert images == {bench.INFERENCE_PERF_IMAGE}

    def test_job_runs_once_and_reports(self):
        job = bench.bench_job(name="j", config_map="j", env={"TARGET": "router"})
        spec = job["spec"]
        assert spec["backoffLimit"] == 0
        c = spec["template"]["spec"]["containers"][0]
        assert c["image"] == bench.INFERENCE_PERF_IMAGE
        assert "inference-perf --config_file /cfg/config.yml" in c["command"][2]
        assert "prefix_cache_report.py" in c["command"][2]
        assert {"name": "TARGET", "value": "router"} in c["env"]

    @pytest.mark.parametrize("bad", ["Model", "a;b", "x" * 60, "-m"])
    def test_rejects_bad_model_names(self, bad):
        with pytest.raises(SystemExit):
            bench.main(["run", "--model", bad])


def _partial(ttft_ms=None):
    lat = {"units": "ms", "p50": 200.0, "p99": 900.0} if ttft_ms else {"units": "s", "p50": 2.0, "p99": 9.0}
    return {"version": "0.2.1", "run": {"uid": "u", "eid": "e", "time": {"start": "2026-11-25T14:30:00+00:00",
                                                                          "end": "2026-11-25T14:31:00+00:00"}},
            "results": {"request_performance": {"aggregate": {
                "latency": {"time_to_first_token": lat},
                "throughput": {"output_token_rate": {"units": "tokens/s", "mean": 950.0}}}}}}


class TestReport:
    def _overlay(self, target, hit=0.9, doc=None):
        return report.overlay(doc or _partial(), stage=1, target=target, run_id="r1", model="Qwen/Qwen3-8B",
                              replicas=4, accelerator="L4", vllm_version="v0.33.0", router_version="v1.0.0",
                              rate_qps=2.0, input_len=6150, output_len=150, hit_rate=hit)

    def test_names_the_run_for_the_comparison(self):
        d = self._overlay("router")
        assert d["run"]["eid"] == "r1-router" and d["run"]["description"] == "llm-d router (prefix-cache aware)"
        assert self._overlay("direct")["run"]["description"] == "Kubernetes Service (round robin)"

    def test_scenario_is_br02_shaped(self):
        d = self._overlay("router")
        router, engine = d["scenario"]["stack"]
        assert router["standardized"] == {"kind": "generic", "tool": "llm-d-router", "tool_version": "v1.0.0"}
        e = engine["standardized"]
        assert (e["kind"], e["role"], e["replicas"], e["model"]["name"]) == ("inference_engine", "replica", 4,
                                                                              "Qwen/Qwen3-8B")
        assert e["accelerator"] == {"model": "L4", "count": 4, "parallelism": {"tp": 1}}
        assert all(c["metadata"]["label"] and c["metadata"]["cfg_id"] and "native" in c for c in (router, engine))
        load = d["scenario"]["load"]["standardized"]
        assert (load["rate_qps"], load["stage"], load["input_seq_len"]["value"]) == (2.0, 1, 6150)

    def test_measured_results_are_kept(self):
        d = self._overlay("direct")
        lat = d["results"]["request_performance"]["aggregate"]["latency"]["time_to_first_token"]
        assert lat == {"units": "s", "p50": 2.0, "p99": 9.0}
        assert d["results"]["observability"]["vllm_prefix_cache_hit_rate"]["aggregated"]["mean"] == 0.9

    def test_no_hit_rate_no_observability(self):
        assert "observability" not in self._overlay("router", hit=None)["results"]

    def test_summary_in_seconds(self):
        assert report.stage_summary(self._overlay("router", doc=_partial(ttft_ms=True)), 2.0) == {
            "rate": 2.0, "ttft_p50": 0.2, "ttft_p99": 0.9, "out_tok_s": 950.0, "hit": 0.9}

    def test_hit_rate_query_is_per_pool_over_the_stage(self):
        q = report.hit_rate_query("support-assistant", 60)
        assert 'vllm:prefix_cache_hits_total{pool="support-assistant"}[60s]' in q
        assert 'vllm:prefix_cache_queries_total{pool="support-assistant"}[60s]' in q

    def test_stage_number_from_file_name(self):
        assert report.stage_of("/r/x/inference-perf.partial.stage_3.yaml") == 3


def test_table_puts_the_two_runs_side_by_side():
    row = {"rate": 2.0, "ttft_p50": 0.25, "ttft_p99": 1.5, "out_tok_s": 900.0, "hit": 0.88}
    slow = {**row, "ttft_p50": 3.1, "hit": 0.2}
    out = bench.table({"direct": [slow], "router": [row]})
    assert "3.10s" in out and "0.25s" in out and "20%" in out and "88%" in out


_FACTS = {"served_model": "Qwen/Qwen3-8B", "replicas": 4, "router_version": "v1.0.0", "vllm_version": "v0.33.0",
          "accelerator": "L4", "instance_type": "g6.2xlarge"}


class TestMarkdownReport:
    def _rows(self):
        row = {"rate": 2.0, "ttft_p50": 0.25, "ttft_p99": 1.5, "out_tok_s": 900.0, "hit": 0.88}
        return {"direct": [{**row, "ttft_p50": 3.1, "hit": 0.2}], "router": [row]}

    def test_is_a_markdown_table_with_both_runs_per_rate(self):
        md = bench.markdown_report(self._rows(), model="support-assistant", facts=_FACTS, run_id="r1")
        lines = md.splitlines()
        assert lines[0] == "# Prefix-cache routing: support-assistant, run r1"
        header = next(i for i, line in enumerate(lines) if line.startswith("| QPS"))
        assert set(lines[header + 1].replace("|", "").replace(":", "")) == {"-"}
        assert lines[header + 2] == "| 2 | 3.10 s | 0.25 s | 1.50 s | 1.50 s | 900 | 900 | 20% | 88% |"
        assert "4 replicas of Qwen/Qwen3-8B on L4 (g6.2xlarge), vLLM v0.33.0" in md
        assert "round robin" in md and "prefix-cache aware" in md

    def test_unknown_values_are_a_dash_not_zero(self):
        rows = {"direct": [{"rate": 1.0, "ttft_p50": None, "ttft_p99": None, "out_tok_s": None, "hit": None}],
                "router": [{"rate": 1.0, "ttft_p50": 0.3, "ttft_p99": 0.9, "out_tok_s": 500.0, "hit": None}]}
        md = bench.markdown_report(rows, model="m", facts={}, run_id="r")
        assert "| 1 | — | 0.30 s | — | 0.90 s | — | 500 | — | — |" in md

    def test_is_written_to_a_file_named_for_the_run(self, tmp_path):
        path = bench.write_report("# x\n", "20261125-143000", str(tmp_path))
        assert path == str(tmp_path / "prefix-cache-results-20261125-143000.md")
        assert open(path, encoding="utf-8").read() == "# x\n"


class TestRunEndToEnd:
    """run() against a fake kubectl: both benchmarks, then the table and the file."""

    def test_benchmarks_both_targets_and_writes_the_comparison(self, monkeypatch, tmp_path, capsys):
        summary = '{"rate": 1.0, "ttft_p50": 0.5, "ttft_p99": 1.0, "out_tok_s": 800.0, "hit": 0.5}'
        applied, calls = [], []

        def fake_kubectl(*args, **kw):
            calls.append(args)
            if args[0] == "logs":
                return "stage 0: /results/x\nRESULT " + summary + "\n"
            return ""

        monkeypatch.setattr(bench, "kubectl", fake_kubectl)
        monkeypatch.setattr(bench, "apply", lambda *objs: applied.extend(objs))
        monkeypatch.setattr(bench, "endpoint_facts", lambda model: dict(_FACTS))
        monkeypatch.setattr(bench, "wait_job", lambda name, timeout: True)
        monkeypatch.setattr(bench, "log", lambda *args, **kw: None)
        monkeypatch.chdir(tmp_path)
        assert bench.main(["run", "--model", "support-assistant", "--rates", "1"]) == 0
        jobs = [o for o in applied if o["kind"] == "Job"]
        assert [j["metadata"]["name"].split("-")[1] for j in jobs] == ["direct", "router"]
        assert not [o for o in applied if o["kind"] in ("Deployment", "StatefulSet", "Pod")]
        assert not [c for c in calls if c[0] in ("scale", "rollout", "port-forward")]
        assert "0.50s" in capsys.readouterr().out
        [written] = list(tmp_path.glob("prefix-cache-results-*.md"))
        assert "| 1 | 0.50 s | 0.50 s |" in written.read_text(encoding="utf-8")

    def test_only_run_and_cleanup_are_commands(self):
        with pytest.raises(SystemExit):
            bench.main(["report"])


class TestRunsOnTheDocumentedPrerequisites:
    """The README asks for python3 with boto3; the driver must not need PyYAML."""

    def test_the_driver_does_not_import_the_report_module(self):
        with open(os.path.join(ROOT, "ops/demos/prefix_cache_bench.py"), encoding="utf-8") as fh:
            source = fh.read()
        assert "import yaml" not in source
        assert "from prefix_cache_report import" not in source and "import prefix_cache_report" not in source


class TestCleanup:
    def test_removes_every_direct_service_also_without_a_model_name(self, monkeypatch):
        calls = []
        monkeypatch.setattr(bench, "kubectl", lambda *args, **kw: calls.append(args))
        monkeypatch.setattr(bench, "log", lambda *args, **kw: None)
        assert bench.cleanup(bench.argparse.Namespace(model=None)) == 0
        services = [c for c in calls if c[:2] == ("delete", "service")]
        assert services, calls
        assert "-l" in services[0] and "app.kubernetes.io/part-of=prefix-cache-demo" in services[0]
        assert bench.MODEL_NS in services[0]
