"""Models that need their own image, layout or parsers can be deployed.

Phase 1 of broader model coverage:

- A model's own serving image. `vllmImage` never took effect: the platform
  image from Terraform always won. The field is kept as it is (existing models
  carry stored defaults of earlier releases in it, which must not start
  winning); the new field `image` wins when set.
- Layout fields: dataParallelSize, expertParallel, quantization, kvCacheDtype,
  reasoningParser, instead of raw extraArgs. A field at its default adds no
  flag, so the pods of existing models do not change.
- Model recipes: what a model family needs (image, layout per GPU, parsers),
  with the source and the date it was checked. new-model applies it.
- p6-b200.48xlarge in the catalog.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import yaml

from recommend_instance import catalog, cli, recipes
from recommend_instance.model import ModelSpec
from recommend_instance.paths import is_valid_image_ref
from ergo_build import ERGO_BUILD  # noqa: E402
from new_model_output import manifest as _show_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RGDS = {name: ROOT / f"platform/config/kro/{name}.yaml" for name in ("vllm-endpoint", "llmd-endpoint", "llmd-disagg-endpoint")}
VLLM_CONTAINERS = {"vllm-endpoint": ["vllm"], "llmd-endpoint": ["modelserver"],
                   "llmd-disagg-endpoint": ["modelserver", "modelserver"]}
STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}

IMAGE_EXPR = ('${schema.spec.?image.orValue("") != "" ? schema.spec.?image.orValue("") : '
              'platformConfig.data.?vllmImage.orValue(schema.spec.vllmImage)}')
LAYOUT_PIECES = [
    '+ (schema.spec.dataParallelSize > 1 ? ["--data-parallel-size", string(schema.spec.dataParallelSize)] : [])',
    '+ (schema.spec.expertParallel ? ["--enable-expert-parallel"] : [])',
    '+ (schema.spec.?quantization.orValue("") != "" ? ["--quantization", schema.spec.?quantization.orValue("")] : [])',
    '+ (schema.spec.?kvCacheDtype.orValue("") != "" ? ["--kv-cache-dtype", schema.spec.?kvCacheDtype.orValue("")] : [])',
    '+ (schema.spec.?reasoningParser.orValue("") != "" ? ["--reasoning-parser", schema.spec.?reasoningParser.orValue("")] : [])',
]
# LLMDDisaggEndpoint can give prefill and decode their own layout, flags and
# environment (from the recipe's pd_cluster rendering); the common fields are
# the fallback. These are the role pieces each pool's args carry.
ROLE_LAYOUT_PIECES = []
for _role in ("prefill", "decode"):
    ROLE_LAYOUT_PIECES += [
        f'+ ((schema.spec.{_role}DataParallelSize > 0 ? schema.spec.{_role}DataParallelSize : schema.spec.dataParallelSize) > 1 ? '
        f'["--data-parallel-size", string(schema.spec.{_role}DataParallelSize > 0 ? schema.spec.{_role}DataParallelSize : schema.spec.dataParallelSize)] : [])',
        f'+ ((schema.spec.{_role}ExpertParallel || schema.spec.expertParallel) ? ["--enable-expert-parallel"] : [])',
        f'+ schema.spec.?{_role}ExtraArgs.orValue([])',
    ]
TP_PIECE = re.compile(r'"--tensor-parallel-size", string\(.*?\), "--max-model-len"')
NEW_FIELDS = {
    "image": "string",
    "dataParallelSize": "integer | default=1 minimum=1",
    "expertParallel": "boolean | default=false",
    "quantization": "string",
    "kvCacheDtype": "string",
    "reasoningParser": "string",
}


def _rgd(name: str, text: str | None = None) -> dict:
    return yaml.safe_load(text if text is not None else RGDS[name].read_text(encoding="utf-8"))


def _vllm_containers(rgd: dict) -> list[dict]:
    out = []
    for res in rgd["spec"]["resources"]:
        tpl = res.get("template") or {}
        if tpl.get("kind") != "Deployment":
            continue
        out += [c for c in tpl["spec"]["template"]["spec"]["containers"] if c.get("command") == ["vllm", "serve"]]
    return out


def _flat(expr: str) -> str:
    return " ".join(w for w in expr.split() if w != "│")


class TestServingTiers:
    @pytest.mark.parametrize("name", RGDS)
    def test_the_new_fields_are_in_the_schema(self, name):
        spec = _rgd(name)["spec"]["schema"]["spec"]
        assert {k: spec.get(k) for k in NEW_FIELDS} == NEW_FIELDS

    @pytest.mark.parametrize("name", RGDS)
    def test_the_old_image_field_is_kept_unchanged(self, name):
        old = _rgd(name, subprocess.run(["git", "show", f"v2026.12.1:{RGDS[name].relative_to(ROOT)}"],
                                         capture_output=True, text=True, check=True, cwd=ROOT).stdout)
        # The field stays; the tag in its default moves with every vLLM update.
        now, then = (r["spec"]["schema"]["spec"]["vllmImage"].rpartition(":") for r in (_rgd(name), old))
        assert now[0] == then[0] and re.fullmatch(r"v\d+\.\d+\.\d+(\.post\d+)?", now[2])

    def test_the_default_image_is_the_platforms(self):
        """One vLLM version: the kinds' fallback is Terraform's vllm_image_tag."""
        tf = (ROOT / "terraform/30.eks/30.cluster/locals.tf").read_text(encoding="utf-8")
        tag = re.search(r'vllm_image_tag\s*=\s*"([^"]+)"', tf).group(1)
        assert {_rgd(n)["spec"]["schema"]["spec"]["vllmImage"].rpartition(":")[2] for n in RGDS} == {tag}

    @pytest.mark.parametrize("name", RGDS)
    def test_a_models_image_wins_over_the_platforms(self, name):
        containers = _vllm_containers(_rgd(name))
        assert [c["name"] for c in containers] == VLLM_CONTAINERS[name]
        assert {c["image"] for c in containers} == {IMAGE_EXPR}

    @pytest.mark.parametrize("name", RGDS)
    def test_each_layout_field_adds_its_flag_only_when_set(self, name):
        for c in _vllm_containers(_rgd(name)):
            args = _flat(c["args"])
            if name == "llmd-disagg-endpoint":
                # The common fields are the fallback; each pool's own layout
                # and flags are appended by the role fields.
                for piece in LAYOUT_PIECES[2:]:
                    assert piece in args, piece
                role = "prefill" if "schema.spec.prefillTensorParallelSize" in args else "decode"
                assert f"schema.spec.{role}TensorParallelSize" in args
                for piece in ROLE_LAYOUT_PIECES:
                    if f".{role}" in piece or f"?{role}" in piece:
                        assert piece in args, piece
            else:
                for piece in LAYOUT_PIECES:
                    assert piece in args, piece
            # Raw extraArgs come last, so a flag the user passes there is the one vLLM keeps.
            assert args.rstrip("}").endswith('+ schema.spec.?extraArgs.orValue([])')

    @pytest.mark.parametrize("name", RGDS)
    def test_models_that_set_none_of_them_get_the_same_flags_as_before(self, name):
        old = _rgd(name, subprocess.run(["git", "show", f"v2026.12.1:{RGDS[name].relative_to(ROOT)}"],
                                         capture_output=True, text=True, check=True, cwd=ROOT).stdout)
        for new_c, old_c in zip(_vllm_containers(_rgd(name)), _vllm_containers(old), strict=True):
            from test_weights_streaming import GPUS, MODEL_PATH_EXPR, load_format_piece
            stripped = _flat(new_c["args"]).replace(MODEL_PATH_EXPR, "schema.spec.model", 1)
            old_args = _flat(old_c["args"])
            # The disaggregated pools use role-specific tensor parallelism;
            # compare the rest of the command with the old common expression.
            stripped = TP_PIECE.sub('"--max-model-len"', stripped)
            # A shared VLLMEndpoint asks for one share of the GPU (test_shared_gpu_memory.py);
            # any other model keeps 0.9.
            stripped = stripped.replace('(schema.spec.shared ? "0.22" : "0.9")', '"0.9"')
            old_args = TP_PIECE.sub('"--max-model-len"', old_args)
            for piece in [*LAYOUT_PIECES, *ROLE_LAYOUT_PIECES, *(load_format_piece(g) for g in GPUS[name])]:
                stripped = stripped.replace(" " + piece, "")
            assert stripped == old_args


def ergo() -> ModelSpec:
    return ModelSpec(model_id="Amazon-FMR/Ergo", params=1_105_550_933_760, num_layers=64, hidden_size=8192,
                     num_heads=64, num_kv_heads=8, head_dim=128, vocab_size=262144, max_position=1048576,
                     architecture="ErgoForCausalLM", is_moe=True, num_experts=256, active_experts=8,
                     checkpoint_quant="mxfp4", checkpoint_quant_method="mxfp4", checkpoint_bytes=625_993_710_592)


def llama() -> ModelSpec:
    return ModelSpec(model_id="org/llama", params=int(8e9), num_layers=32, hidden_size=4096, num_heads=32,
                     num_kv_heads=8, head_dim=128, vocab_size=128256, max_position=131072,
                     architecture="LlamaForCausalLM")


@pytest.fixture
def new_model(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")

    def run(argv, spec):
        monkeypatch.setattr(cli, "fetch_model", lambda _id, _token: spec)
        monkeypatch.setattr(cli, "detect_region", lambda explicit: explicit or "us-east-1")
        monkeypatch.setattr(cli, "resolve_prices", lambda _r, _f, _v: (dict(STATIC_PRICES), "static catalog"))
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


class TestImage:
    def test_vllm_image_is_written_to_the_manifest(self, new_model):
        code, out, err = new_model(["--vllm-image", "vllm/vllm-openai:v0.40.0"], llama())
        assert code == 0, out + err
        assert _manifest(out)["spec"]["image"] == "vllm/vllm-openai:v0.40.0"

    def test_without_it_there_is_no_image_field(self, new_model):
        assert "image" not in _manifest(new_model([], llama())[1])["spec"]

    @pytest.mark.parametrize("ref", [
        "vllm/vllm-openai:v0.40.0", "public.ecr.aws/org/vllm:1.2", "registry.example.com:5000/a/b:tag",
        "vllm/vllm-openai@sha256:" + "a" * 64, "vllm/vllm-openai:amazon-fmr-ergo",
    ])
    def test_valid_references_are_accepted(self, ref):
        assert is_valid_image_ref(ref)

    @pytest.mark.parametrize("ref", [
        "", "vllm/vllm-openai:v1\nkind: Pod", 'a"b', "a b", "Vllm/Upper", "vllm/vllm:$(id)", "-x", "a//b",
    ])
    def test_anything_else_is_refused(self, ref, new_model):
        assert not is_valid_image_ref(ref)
        if ref:
            code, _, err = new_model(["--vllm-image", ref], llama())
            assert code != 0 and "--vllm-image" in err


class TestPrecisionFields:
    def test_fp8_weights_are_a_field(self, new_model):
        spec = _manifest(new_model(["--quant", "fp8"], llama())[1])["spec"]
        assert spec["quantization"] == "fp8"
        assert "--quantization" not in (spec.get("extraArgs") or [])

    def test_an_fp8_kv_cache_is_a_field(self, new_model):
        spec = _manifest(new_model(["--kv-quant", "fp8"], llama())[1])["spec"]
        assert spec["kvCacheDtype"] == "fp8"
        assert "--kv-cache-dtype" not in (spec.get("extraArgs") or [])

    def test_a_flag_the_user_passed_is_not_set_twice(self, new_model):
        spec = _manifest(new_model(["--kv-quant", "fp8", "--extra-arg=--kv-cache-dtype", "--extra-arg=fp8"],
                                   llama())[1])["spec"]
        assert "kvCacheDtype" not in spec and spec["extraArgs"].count("--kv-cache-dtype") == 1


class TestRecipes:
    def test_there_is_no_built_in_recipe(self):
        # Every model's recipe is the site's, Ergo's included.
        assert not hasattr(recipes, "RECIPES")
        r = recipes.recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo")
        assert r.source == "https://recipes.vllm.ai/Amazon-FMR/Ergo"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", r.checked) and is_valid_image_ref(r.image)

    def test_every_layout_fits_the_node_it_is_for(self):
        gpus = {i.gpu: i.num_gpus for i in catalog.INSTANCES if i.num_gpus == 8}
        r = recipes.recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo")
        for gpu, layout in r.layouts.items():
            assert gpu in gpus, gpu
            assert gpus[gpu] % layout.gpus == 0, (gpu, layout)

    def test_ergo_on_h200_gets_the_documented_layout(self, new_model):
        code, out, err = new_model(["--instance-type", "p5en.48xlarge"], ergo())
        assert code == 0, out + err
        spec = _manifest(out)["spec"]
        # The build the recipe's tag points to (conftest: its 2026-12-13 build),
        # with the layout the site renders on H200's page.
        assert spec["image"] == f"vllm/vllm-openai:amazon-fmr-ergo@{ERGO_BUILD}"
        assert (spec["gpuCount"], spec["tensorParallelSize"]) == (8, 8) and "dataParallelSize" not in spec
        assert spec["expertParallel"] is True
        assert (spec["toolCallParser"], spec["reasoningParser"]) == ("ergo", "ergo")
        assert "Ergo's recipe" in out
        out = new_model(["--instance-type", "p5en.48xlarge", "--verbose"], ergo())[1]
        assert "recipes.vllm.ai" in out and recipes.recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo").checked in out

    def test_ergo_on_b300_runs_tp8(self, new_model):
        spec = _manifest(new_model(["--instance-type", "p6-b300.48xlarge"], ergo())[1])["spec"]
        assert spec["tensorParallelSize"] == 8 and "dataParallelSize" not in spec
        assert spec["expertParallel"] is True

    def test_a_gpu_without_a_documented_layout_says_so(self, new_model):
        code, out, err = new_model(["--instance-type", "p6-b200.48xlarge"], ergo())
        assert code == 0, out + err
        spec = _manifest(out)["spec"]
        assert spec["image"] == f"vllm/vllm-openai:amazon-fmr-ergo@{ERGO_BUILD}" and spec["expertParallel"] is True
        # TP8, the engine the recipe documents for B300: said on the Serving row
        text = " ".join(w for w in out.split() if w != "│")
        assert "Ergo's recipe, documented for B300 and H200" in text and "no documented layout" not in text

    def test_an_explicit_image_beats_the_recipe(self, new_model):
        spec = _manifest(new_model(["--vllm-image", "example.com/my/vllm:1"], ergo())[1])["spec"]
        assert spec["image"] == "example.com/my/vllm:1"

    def test_an_explicit_tool_parser_beats_the_recipe(self, new_model):
        spec = _manifest(new_model(["--tool-call-parser", "none"], ergo())[1])["spec"]
        assert "toolCallParser" not in spec and spec["reasoningParser"] == "ergo"

    def test_a_model_without_a_recipe_is_unchanged(self, new_model):
        spec = _manifest(new_model([], llama())[1])["spec"]
        assert not {"image", "dataParallelSize", "expertParallel", "reasoningParser"} & set(spec)


class TestCatalog:
    def test_p6_b200_is_known(self):
        b200 = next(i for i in catalog.INSTANCES if i.name == "p6-b200.48xlarge")
        # From EC2 DescribeInstanceTypes (us-east-1, 2026-12-03): 8x B200 183,359 MiB, 2 TiB host memory.
        assert (b200.num_gpus, b200.vram_gb, b200.mem_gb, b200.gpu) == (8, 179, 2048, "B200 180GB")
        assert b200.compute_capability == "10.0" and b200.needs_capacity_block
        assert catalog.nodepool_refusal(b200, "gpu-inference") is None



def test_the_ergo_build_runs_on_the_nodes_driver_without_compat_libraries():
    # Its CUDA is 13.0 (conftest), which the nodes' driver (580) serves: the
    # image's compatibility libraries first gave CUDA error 803 (2026-12-16).
    from recommend_instance.recipes import recipe_for
    env = dict(recipe_for("ErgoForCausalLM", "Amazon-FMR/Ergo").extra_env)
    assert "LD_LIBRARY_PATH" not in env
