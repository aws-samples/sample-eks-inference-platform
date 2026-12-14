"""Model records: where each model runs (placement), its multi-node group,
its last load time, traffic now vs the 5-min average, latency with its
source, and the labels and totals every number needs (windows,
cost.bedrockHourly)."""
from bench_scenario import L4_LEADER, L4_WORKER, Q8_POD, Q14_LEADER, Q14_WORKER, RTX_NODE, Bench, ts


def model(sections, name):
    return next(m for m in sections["models"] if m["name"] == name)


def test_placement_of_a_single_node_model():
    assert model(Bench().sections(), "qwen3-8b")["placement"] == {
        "instance": "g7.2xlarge", "count": 1, "gpu": "RTX PRO 4500", "gpuMemGiB": 32, "gpus": 1,
        "capacityType": "spot", "nodes": [RTX_NODE]}


def test_placement_of_a_multi_node_model():
    p = model(Bench().sections(), "qwen3-14b")["placement"]
    assert p == {"instance": "g6.8xlarge", "count": 2, "gpu": "L4", "gpuMemGiB": 22, "gpus": 1,
                 "capacityType": "on-demand", "nodes": sorted([L4_LEADER, L4_WORKER])}


def test_placement_without_a_scheduled_pod_is_null():
    b = Bench()
    b.unschedule(Q8_POD, created="2026-12-07T08:50:00Z")
    assert model(b.sections(), "qwen3-8b")["placement"] is None


def test_group_of_a_multi_node_model():
    g = model(Bench().sections(), "qwen3-14b")["group"]
    assert (g["nodes"], g["tp"], g["pp"], g["efa"], g["costHr"], g["ready"]) == (2, 1, 2, True, 4.03, 2)
    assert [(m["pod"], m["role"], m["node"], m["ready"], m["worker"]) for m in g["members"]] == [
        (Q14_LEADER, "leader", L4_LEADER, True, 0), (Q14_WORKER, "worker", L4_WORKER, True, 1)]
    assert model(Bench().sections(), "qwen3-8b")["group"] is None


def test_last_load_from_pod_creation_to_ready_and_kept_after_the_pod_is_gone():
    b = Bench()
    s = b.sections()
    assert model(s, "qwen3-8b")["lastLoad"] == {"seconds": 419, "endedAt": ts("2026-12-07T06:30:08Z")}
    assert model(s, "qwen3-14b")["lastLoad"] == {"seconds": 559, "endedAt": ts("2026-12-07T06:42:32Z")}
    b.raw["pods"] = [p for p in b.raw["pods"] if p["metadata"]["name"] != Q8_POD]
    assert model(b.sections(), "qwen3-8b")["lastLoad"]["seconds"] == 419


def test_last_load_is_null_before_a_first_load():
    b = Bench()
    b.rewind_to_load(Q8_POD, started="2026-12-07T08:50:00Z")
    assert model(b.sections(), "qwen3-8b")["lastLoad"] is None


def test_latency_from_vllm_with_its_source():
    b = Bench()
    b.inputs["litellm_traffic"] = {"qwen3-8b": {"rpm": 119.3, "tps": 231.9, "inTps": 54.9, "ttftP50": 75,
                                                "ttftP95": 97, "p50": 3487, "p95": 4849, "errPct": 0.0,
                                                "spendHr": 0.0, "rpmNow": 41.0, "tpsNow": 80.0}}
    b.inputs["vllm_latency"] = {"qwen3-8b": {"ttftP50": 55, "ttftP95": 77, "p50": 2410, "p95": 4650, "requests": 600}}
    s = b.sections()
    m8, m14 = model(s, "qwen3-8b"), model(s, "qwen3-14b")
    assert (m8["ttftP50"], m8["ttftP95"], m8["p50"], m8["p95"], m8["latencySource"]) == (55, 77, 2410, 4650, "vllm")
    assert (m8["rpm"], m8["rpmNow"], m8["tps"], m8["tpsNow"]) == (119.3, 41.0, 231.9, 80.0)
    assert m14["latencySource"] == "litellm" and m14["ttftP95"] is None


def test_no_traffic_is_zero_with_an_unknown_error_rate():
    b = Bench()
    b.inputs["litellm_traffic"] = {}
    m8 = model(b.sections(), "qwen3-8b")
    assert (m8["rpm"], m8["rpmNow"], m8["tps"], m8["tpsNow"], m8["errPct"]) == (0, 0, 0, 0, None)


def test_traffic_unknown_without_litellm_metrics_is_null():
    m8 = model(Bench().sections(), "qwen3-8b")
    assert (m8["rpm"], m8["rpmNow"], m8["tps"], m8["tpsNow"], m8["errPct"]) == (None, None, None, None, None)


def test_windows_label_every_number():
    assert Bench().sections()["windows"] == {"traffic": "5m", "now": "60s", "latency": "5m", "gpu": "now"}


def test_cost_has_bedrock_next_to_the_nodes():
    b = Bench()
    b.inputs["litellm_traffic"] = {}
    s = b.sections()
    assert s["cost"]["bedrockHourly"] == 0.0
    assert s["cost"]["hourly"] == 5.0325, "the review's total: 0.077 x 2 + 0.0322 + 0.0776 + 0.7399 + 2.0144 x 2"
    assert Bench().sections()["cost"]["bedrockHourly"] is None, "unknown without LiteLLM traffic"
