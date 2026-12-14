"""Node records: NotReady nodes stay listed and billed, capacity (vCPU, RAM),
capacity type, per-GPU DCGM data in MiB, the multi-node group a node serves,
and one GPU summary for every screen."""
import copy

from dash_testlib import FIXTURES, load_fixture
from dashboard import cost, dcgm, models, nodes, prom
from dashboard.k8s import project_node, project_pod

BENCH = load_fixture("bench_k8s.json.in")
L4_LEADER = "ip-10-10-10-125.us-west-2.compute.internal"
L4_WORKER = "ip-10-10-3-239.us-west-2.compute.internal"
RTX = "ip-10-10-32-52.us-west-2.compute.internal"


def bench_nodes(raw=None):
    return models.node_records([project_node(n) for n in (raw or BENCH["nodes"])])[0]


def bench_pods():
    return models.pod_records([project_pod(p) for p in BENCH["pods"]], ("qwen3-8b", "qwen3-14b"))


def dcgm_bench():
    with open(f"{FIXTURES}/dcgm_metrics.txt.in", encoding="utf-8") as f:
        return dcgm.aggregate(prom.parse_text(f.read(), dcgm.METRICS))


def test_capacity_and_capacity_type():
    n = {x["name"]: x for x in bench_nodes()}
    assert (n[RTX]["vcpu"], n[RTX]["memCapMi"], n[RTX]["capacityType"], n[RTX]["ready"]) == (8, 30798, "spot", True)
    assert n[L4_LEADER]["capacityType"] == "on-demand"


def test_capacity_unknown_is_null():
    raw = copy.deepcopy(BENCH["nodes"][0])
    raw["status"].pop("capacity")
    rec = bench_nodes([raw])[0]
    assert rec["vcpu"] is None and rec["memCapMi"] is None


def test_a_not_ready_node_stays_listed_and_billed():
    raw = copy.deepcopy(BENCH["nodes"])
    for n in raw:
        if n["metadata"]["name"] == L4_WORKER:
            for c in n["status"]["conditions"]:
                if c["type"] == "Ready":
                    c["status"] = "False"
    recs, alerts = models.node_records([project_node(n) for n in raw])
    worker = next(n for n in recs if n["name"] == L4_WORKER)
    assert worker["ready"] is False
    assert {"node": L4_WORKER, "issue": "NotReady", "sev": "warn"} in alerts
    out = cost.compute_cost(recs, "us-west-2", {"g6.8xlarge": 2.0144}, False, {})
    assert worker["hourly"] == 2.0144 and out["gpuHourly"] >= 2 * 2.0144


def test_per_gpu_data_from_dcgm_in_mib():
    agg = dcgm_bench()
    host = agg[L4_LEADER]
    assert host["gpus"] == [{"idx": 0, "util": 0, "memUsedMi": 19230, "memTotalMi": 22563}]
    assert host["util"] == [0] and host["mem"] == [85]


def test_enriched_nodes_carry_gpus_and_group():
    out = {n["name"]: n for n in nodes.enrich_nodes(bench_nodes(), bench_pods(), dcgm_bench())}
    leader, worker, rtx = out[L4_LEADER], out[L4_WORKER], out[RTX]
    assert leader["gpus"] == [{"idx": 0, "util": 0, "memUsedMi": 19230, "memTotalMi": 22563}]
    assert (leader["gpuMemUsedMi"], leader["gpuMemTotalMi"]) == (19230, 22563)
    assert (leader["group"], leader["role"]) == ("qwen3-14b", "leader")
    assert (worker["group"], worker["role"]) == ("qwen3-14b", "worker")
    assert (rtx["group"], rtx["role"]) == (None, None)
    assert rtx["gpus"] is None and rtx["gpuMemUsedMi"] is None, "no DCGM sample for it: unknown, not 0"
    cpu = next(n for n in out.values() if not n["gpu"])
    assert cpu["gpus"] == [] and cpu["gpuMemTotalMi"] is None


def test_enrich_does_not_modify_its_input():
    recs = bench_nodes()
    before = copy.deepcopy(recs)
    nodes.enrich_nodes(recs, bench_pods(), dcgm_bench())
    assert recs == before


def test_gpu_summary_counts_busy_gpus_and_util_of_reporting_ones():
    gpu_nodes = [{"name": "a", "gpu": 1, "gpus": [{"idx": 0, "util": 100, "memUsedMi": 1, "memTotalMi": 2}]},
                 {"name": "b", "gpu": 1, "gpus": [{"idx": 0, "util": 0, "memUsedMi": 1, "memTotalMi": 2}]},
                 {"name": "c", "gpu": 1, "gpus": None},                  # exporter not scraped yet
                 {"name": "d", "gpu": 0, "gpus": []}]
    assert nodes.gpu_summary(gpu_nodes) == {"busy": 1, "total": 3, "reporting": 2, "avgUtil": 50, "maxUtil": 100}


def test_gpu_summary_without_data_is_null_not_zero():
    assert nodes.gpu_summary([{"name": "c", "gpu": 2, "gpus": None}]) == {
        "busy": None, "total": 2, "reporting": 0, "avgUtil": None, "maxUtil": None}
    assert nodes.gpu_summary([]) == {"busy": 0, "total": 0, "reporting": 0, "avgUtil": None, "maxUtil": None}


def test_gpu_records_mark_unscraped_gpus_unknown():
    recs = models.gpu_records([{"name": "x.internal", "gpu": 2, "instance": "g6.12xlarge"}], [], [], {})
    assert recs[0]["util"] == [None, None] and recs[0]["mem"] == [None, None]
