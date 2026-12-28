"""A model with a recipe runs on the GPU types its recipe documents.

Karpenter chooses the instance, as everywhere in the platform, but for such a
model only among those GPU types (spec.gpuNames -> a node-affinity expression
on karpenter.k8s.aws/instance-gpu-name). Found live (Stockholm, 2026-12-03):
Ergo's recipe documents H200 and B300; Karpenter took a cheaper B200 Spot node,
on which the recipe's image failed at the end of the weight load.

- No recipe, or none of its GPU types fits or is offered: unchanged, any type
  that fits (and the recommender says the layout is untested).
- An explicit --instance-type wins.
- A model without gpuNames renders exactly the node affinity it had, so no
  existing model's pod changes (kro output checked on a live cluster).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from recommend_instance import catalog, cli
from recommend_instance.model import ModelSpec
from recommend_instance.recipes import gpu_name
from new_model_output import manifest as _show_manifest, manifest_text as _show_manifest_text  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
RGDS = ("vllm-endpoint", "llmd-endpoint", "llmd-disagg-endpoint", "multinode-endpoint")
STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}
FLOOR = ('{"key": "karpenter.k8s.aws/instance-gpu-memory", "operator": "Gt", "values": '
         '[string(schema.spec.minVramPerGpuGiB > 0 ? ((schema.spec.minVramPerGpuGiB - 1) * 1024) - 1 : 0)]}')
GPU_TYPES = ('(size(schema.spec.?gpuNames.orValue([])) > 0 ? [{"key": "karpenter.k8s.aws/instance-gpu-name", '
             '"operator": "In", "values": schema.spec.?gpuNames.orValue([])}] : [])')


def _affinities(name: str) -> list:
    rgd = yaml.safe_load((ROOT / f"platform/config/kro/{name}.yaml").read_text(encoding="utf-8"))
    found = []

    def walk(o):
        if isinstance(o, dict):
            if "nodeSelectorTerms" in o:
                found.append(o["nodeSelectorTerms"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(rgd["spec"]["resources"])
    return found


# The node's largest GPU count (spec.maxGpusPerNode, test_max_gpus_per_node.py): the kinds
# whose manifests carry new-model's list of GPU types.
GPUS_PER_NODE = ('(schema.spec.?maxGpusPerNode.orValue(0) > 0 ? [{"key": "karpenter.k8s.aws/instance-gpu-count", '
                 '"operator": "Lt", "values": [string(schema.spec.?maxGpusPerNode.orValue(0) + 1)]}] : [])')
WITH_GPUS_PER_NODE = ("vllm-endpoint", "llmd-endpoint", "multinode-endpoint")


class TestServingKinds:
    @pytest.mark.parametrize("name", RGDS)
    def test_the_field(self, name):
        spec = yaml.safe_load((ROOT / f"platform/config/kro/{name}.yaml").read_text(encoding="utf-8"))
        assert spec["spec"]["schema"]["spec"]["gpuNames"] == "[]string"

    @pytest.mark.parametrize("name", RGDS)
    def test_the_memory_floor_and_the_gpu_types(self, name):
        terms = _affinities(name)
        assert terms
        tail = " + " + GPUS_PER_NODE if name in WITH_GPUS_PER_NODE else ""
        for t in terms:
            assert t == [{"matchExpressions": "${[" + FLOOR + "] + " + GPU_TYPES + tail + "}"}]

    def test_without_gpu_names_the_affinity_is_what_it_was(self):
        # What kro rendered from the expression on the live cluster for a model
        # without gpuNames, and what the previous release's YAML says.
        old = yaml.safe_load(__import__("subprocess").run(
            ["git", "show", "v2026.12.1:platform/config/kro/vllm-endpoint.yaml"],
            capture_output=True, text=True, check=True, cwd=ROOT).stdout)
        before = []

        def walk(o):
            if isinstance(o, dict):
                if "nodeSelectorTerms" in o:
                    before.append(o["nodeSelectorTerms"])
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(old["spec"]["resources"])
        (expr,) = before[0][0]["matchExpressions"]
        assert (expr["key"], expr["operator"]) == ("karpenter.k8s.aws/instance-gpu-memory", "Gt")
        assert expr["values"] == ["${string(schema.spec.minVramPerGpuGiB > 0 ? "
                                  "((schema.spec.minVramPerGpuGiB - 1) * 1024) - 1 : 0)}"]
        assert "values\": [" + expr["values"][0][2:-1] + "]" in FLOOR


def test_karpenters_gpu_name_is_ec2s_lower_cased():
    # EC2 DescribeInstanceTypes GpuInfo.Gpus[0].Name, 2026-12-03; Karpenter lower-cases it.
    ec2 = {"p5en.48xlarge": "H200", "p5e.48xlarge": "H200", "p6-b200.48xlarge": "B200", "p6-b300.48xlarge": "B300"}
    for inst in catalog.INSTANCES:
        if inst.name in ec2:
            assert gpu_name(inst.gpu) == ec2[inst.name].lower(), inst.name


def ergo() -> ModelSpec:
    # As fetch_model reads it: the attention layout and expert sizes from its config.json.
    import json

    from recommend_instance import arch
    cfg = json.loads((Path(__file__).resolve().parent / "fixtures/hf_configs/Amazon-FMR_Ergo.json").read_text())
    moe = arch.moe(cfg, 1_105_550_933_760)
    return ModelSpec(model_id="Amazon-FMR/Ergo", params=1_105_550_933_760, num_layers=64, hidden_size=8192,
                     num_heads=64, num_kv_heads=8, head_dim=128, vocab_size=262144, max_position=1048576,
                     architecture="ErgoForCausalLM", is_moe=True, num_experts=256, active_experts=8,
                     checkpoint_quant="mxfp4", checkpoint_quant_method="mxfp4", checkpoint_bytes=625_993_710_592,
                     attn=arch.attention(cfg), active_params=moe.active_params, expert_params=moe.expert_params)


def llama() -> ModelSpec:
    return ModelSpec(model_id="org/llama", params=int(70e9), num_layers=80, hidden_size=8192, num_heads=64,
                     num_kv_heads=8, head_dim=128, vocab_size=128256, max_position=131072,
                     architecture="LlamaForCausalLM")


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("PLATFORM_MODEL_CACHE_BUCKET", raising=False)

    def run(argv, spec, offered=None):
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _t: spec)
        monkeypatch.setattr(cli, "detect_region", lambda e: e or "eu-north-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda *_: (dict(STATIC_PRICES), "static catalog"))
        monkeypatch.setattr(cli, "resolve_offerings", lambda *_: offered)
        try:
            code = cli.main([spec.model_id, *argv, "--show-manifest"])
        except SystemExit as e:
            out, err = capsys.readouterr()
            return (e.code, out, err) if isinstance(e.code, int) else (1, out, err + str(e.code))
        out, err = capsys.readouterr()
        return code, out, err

    return run


def _manifest(out: str) -> dict:
    return _show_manifest(out)


# eu-north-1, 2026-12-03: H200 (p5en, p5e) and B200 offered, no B300.
STOCKHOLM = frozenset(i.name for i in catalog.INSTANCES if i.name != "p6-b300.48xlarge")
# eu-west-3: B200 offered, no H200 or B300.
PARIS = frozenset(i.name for i in catalog.INSTANCES if i.name not in
                  {"p5en.48xlarge", "p5e.48xlarge", "p6-b300.48xlarge"})


class TestNewModel:
    def test_a_recipe_model_runs_on_its_documented_gpu_types(self, new_model):
        code, out, err = new_model([], ergo(), STOCKHOLM)
        assert code == 0, out + err
        spec = _manifest(out)["spec"]
        # The types that run the manifest as written: the recipe's flags depend
        # on the type (B300's page differs); B200 renders H200's manifest.
        best = re.search(r"^│  ✓ (\S+)", out, flags=re.M).group(1)
        assert gpu_name(next(i.gpu for i in catalog.INSTANCES if i.name == best)) == "h200"
        assert set(spec["gpuNames"]) == {"h200", "b200"}
        assert "instanceType" not in spec, "Karpenter still chooses the instance"

    def test_the_layouts_flags_and_environment_come_with_it(self, new_model):
        _, out, _ = new_model([], ergo(), STOCKHOLM)
        spec = _manifest(out)["spec"]
        extra = spec["extraArgs"]
        # The H200 page's command (TP8): no MoE backend or all2all flag of its own.
        assert spec["tensorParallelSize"] == 8 and "dataParallelSize" not in spec
        assert "--moe-backend" not in extra and "--all2all-backend" not in extra
        env = spec["extraEnv"]
        assert env["VLLM_USE_RUST_FRONTEND"] == "1", "the recipe's own env stays"
        # A 626 GB model gets the platform's hour.
        assert env["VLLM_ENGINE_READY_TIMEOUT_S"] == "3600"
        assert "LD_LIBRARY_PATH" not in env, "the nodes' driver serves the build's CUDA 13.0"
        assert "deep_gemm_mega_moe" not in extra, "not the B300 layout's"

    def test_on_b300_its_own_flags(self, new_model):
        _, out, _ = new_model(["--instance-type", "p6-b300.48xlarge"], ergo(), frozenset(i.name for i in catalog.INSTANCES))
        extra = _manifest(out)["spec"]["extraArgs"]
        assert extra[extra.index("--moe-backend") + 1] == "deep_gemm_mega_moe" and "marlin" not in extra

    def test_without_a_documented_type_here_the_closest_is_used_and_said(self, new_model):
        # No H200 or B300 here: B200 has B300's compute capability (choice.closeness).
        code, out, _ = new_model([], ergo(), PARIS)
        assert code == 0 and _manifest(out)["spec"]["gpuNames"] == ["b200"]
        text = " ".join(w for w in out.split() if w != "│")
        assert re.search(r"^│  ✓ p6-b200\.48xlarge", out, flags=re.M)
        assert "Ergo's recipe was published for B300 and H200; eu-north-1 offers neither" in text
        assert "same GPU architecture as the recipe's B300" in text

    def test_an_explicit_instance_type_wins(self, new_model):
        _, out, _ = new_model(["--instance-type", "p6-b200.48xlarge"], ergo(), STOCKHOLM)
        spec = _manifest(out)["spec"]
        assert "gpuNames" not in spec

    def test_on_llm_d_an_explicit_instance_type_keeps_its_gpu_type(self, new_model):
        # The llm-d kinds have no instanceType. Live (bench, 2026-12-17): with neither field, an
        # H200 model that scaled to zero woke on a p6-b300 node, more than twice the price.
        code, out, err = new_model(["--tier", "llm-d", "--instance-type", "p5en.48xlarge"], ergo(),
                                   frozenset(i.name for i in catalog.INSTANCES))
        assert code == 0, out + err
        spec = _manifest(out)["spec"]
        assert spec["gpuNames"] == ["h200"] and "instanceType" not in spec
        assert "gpuNames: [h200]" in err

    def test_a_model_without_a_recipe_lists_the_types_that_run_it(self, new_model):
        """70B in bf16 on 2 GPUs: only g7e sells 2-GPU nodes of a GPU that holds it."""
        _, out, _ = new_model([], llama(), STOCKHOLM)
        assert _manifest(out)["spec"]["gpuNames"] == ["rtx-pro-server-6000"]


def test_a_group_of_a_recipes_gpu_type_gets_that_types_flags(new_model):
    # Ergo in bf16 (2.2 TB) fits no single node: a group of H200 nodes needs
    # the H200 layout's MoE kernel (Marlin) and environment all the same.
    big = ergo()
    big.checkpoint_quant = big.checkpoint_quant_method = ""
    big.checkpoint_bytes = 0
    big.model_id = "Amazon-FMR/Ergo-bf16"
    code, out, err = new_model([], big, STOCKHOLM)
    assert code == 0, out + err
    m = _manifest(out)
    assert m["kind"] == "MultiNodeEndpoint" and m["spec"]["gpuNames"] == ["h200"]
    extra = m["spec"]["extraArgs"]
    assert extra[extra.index("--moe-backend") + 1] == "marlin"
    assert m["spec"]["extraEnv"]["NCCL_CUMEM_ENABLE"] == "1"


def test_a_documented_layout_keeps_its_own_kernel(new_model):
    from recommend_instance import catalog as cat
    _, out, _ = new_model(["--instance-type", "p6-b300.48xlarge"], ergo(), frozenset(i.name for i in cat.INSTANCES))
    extra = _manifest(out)["spec"]["extraArgs"]
    assert extra.count("--moe-backend") == 1 and extra[extra.index("--moe-backend") + 1] == "deep_gemm_mega_moe"
