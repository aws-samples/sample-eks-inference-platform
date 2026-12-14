"""new-model sizes a checkpoint as it is stored, and deploys what it sized.

Two faults, one class: the manifest must match the sizing.

1. A checkpoint that is already quantized was sized as bf16. `--quant`
   defaulted to bf16 and the checkpoint's own `quantization_config` was never
   read. Amazon-FMR/Ergo (1.1T parameters, MXFP4, 626 GB on disk) was reported
   as needing 2,371 GB and fitting no instance, with the advice to re-run with
   `--quant int4` — which vLLM cannot do to an MXFP4 checkpoint. It is served
   on one 8x H200 node.
2. `--quant` and `--kv-quant` only changed the sizing. The manifest never told
   vLLM, so a bf16 checkpoint sized for int4 still loaded bf16 weights and ran
   out of memory on the node picked for it.

Now: a pre-quantized checkpoint is sized from its real size at its own format,
and another `--quant` is refused; `--quant fp8` on an unquantized checkpoint
and `--kv-quant fp8` reach vLLM as flags; a precision vLLM cannot produce at
load time is shown as a what-if but never deployed.
"""
from __future__ import annotations

import json
import re
import urllib.error

import pytest
import yaml

from recommend_instance import catalog, cli, model as model_mod
from recommend_instance.model import ModelSpec, checkpoint_quant_from_config
from recommend_instance.vram import estimate_vram
from new_model_output import manifest as _show_manifest, manifest_text as _show_manifest_text  # noqa: E402,F401

STATIC_PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}
ERGO_BYTES = 625_993_710_592          # model.safetensors.index.json total_size
GIB = 1024 ** 3


def ergo() -> ModelSpec:
    return ModelSpec(model_id="Amazon-FMR/Ergo", params=1_105_550_933_760, num_layers=64, hidden_size=8192,
                     num_heads=64, num_kv_heads=8, head_dim=128, vocab_size=262144, max_position=1048576,
                     architecture="ErgoForCausalLM", is_moe=True, num_experts=256, active_experts=8,
                     checkpoint_quant="mxfp4", checkpoint_quant_method="mxfp4", checkpoint_bytes=ERGO_BYTES)


def llama(params_b: float = 8.0) -> ModelSpec:
    return ModelSpec(model_id="org/llama", params=int(params_b * 1e9), num_layers=32, hidden_size=4096,
                     num_heads=32, num_kv_heads=8, head_dim=128, vocab_size=128256, max_position=131072,
                     architecture="LlamaForCausalLM")


@pytest.fixture
def new_model(monkeypatch, capsys):
    """Run `new-model` with a stubbed model and the static price table:
    (exit code, stdout, stderr), a sys.exit("error: ...") as code 1."""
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


def _kind(out: str) -> str:
    return yaml.safe_load(_manifest(out))["kind"]


def _manifest(out: str) -> str:
    """The printed manifest, without the frame the CLI draws around it."""
    return _show_manifest_text(out)


def _extra_args(out: str) -> list[str]:
    """The extraArgs list of the printed manifest."""
    m = re.search(r"^  extraArgs:.*\n((?:    - .*(?:\n|$))+)", _manifest(out), flags=re.M)
    return [json.loads(v) if v.startswith('"') else v
            for v in re.findall(r"^    - (.*)$", m.group(1), flags=re.M)] if m else []


class TestTheCheckpointsFormatIsRead:
    @pytest.mark.parametrize("qc, label", [
        ({"quant_method": "mxfp4"}, "mxfp4"),
        ({"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}, "fp8"),
        ({"quant_method": "awq", "bits": 4}, "awq4"),
        ({"quant_method": "gptq", "bits": 4}, "gptq4"),
        ({"quant_method": "gptq", "bits": 8}, "int8"),
        ({"quant_method": "bitsandbytes", "load_in_4bit": True}, "nf4"),
        ({"quant_method": "bitsandbytes", "load_in_8bit": True}, "int8"),
        ({"quant_method": "compressed-tensors",
          "config_groups": {"g": {"weights": {"num_bits": 4, "type": "int"}}}}, "int4"),
        ({"quant_method": "compressed-tensors",
          "config_groups": {"g": {"weights": {"num_bits": 8, "type": "float"}}}}, "fp8"),
        ({"quant_method": "compressed-tensors",
          "config_groups": {"g": {"weights": {"num_bits": 8, "type": "int"}}}}, "int8"),
        ({"quant_method": "something-new", "bits": 4}, "int4"),
    ])
    def test_a_known_format_maps_to_its_size_class(self, qc, label):
        assert checkpoint_quant_from_config({"quantization_config": qc}) == (label, qc["quant_method"])

    def test_an_unquantized_checkpoint_has_no_format(self):
        assert checkpoint_quant_from_config({"torch_dtype": "bfloat16"}) == ("", "")

    def test_an_unknown_format_without_a_bit_width_is_reported_but_not_guessed(self):
        assert checkpoint_quant_from_config({"quantization_config": {"quant_method": "mystery"}}) == ("", "mystery")

    def test_the_size_on_disk_comes_from_the_safetensors_index(self, monkeypatch):
        pages = {
            "https://huggingface.co/Amazon-FMR/Ergo/resolve/main/config.json": {
                "architectures": ["ErgoForCausalLM"], "num_hidden_layers": 64, "hidden_size": 8192,
                "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 262144,
                "num_experts": 256, "num_experts_per_tok": 8, "quantization_config": {"quant_method": "mxfp4"}},
            "https://huggingface.co/api/models/Amazon-FMR/Ergo": {
                "safetensors": {"parameters": {"F32": 2283306752, "BF16": 20935868416, "U8": 1082331758592}}},
            "https://huggingface.co/Amazon-FMR/Ergo/resolve/main/model.safetensors.index.json": {
                "metadata": {"total_size": ERGO_BYTES}, "weight_map": {}},
        }

        def fake_get(url, _token):
            if url not in pages:
                raise urllib.error.HTTPError(url, 404, "not found", {}, None)
            return pages[url]

        monkeypatch.setattr(model_mod, "_http_get_json", fake_get)
        spec = model_mod.fetch_model("Amazon-FMR/Ergo", None)
        assert (spec.checkpoint_quant, spec.checkpoint_bytes) == ("mxfp4", ERGO_BYTES)

    def test_a_single_file_checkpoint_is_sized_from_its_file(self, monkeypatch):
        pages = {
            "https://huggingface.co/org/small-awq/resolve/main/config.json": {
                "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 16, "hidden_size": 2048,
                "num_attention_heads": 16, "quantization_config": {"quant_method": "awq", "bits": 4}},
            "https://huggingface.co/api/models/org/small-awq?blobs=true": {
                "siblings": [{"rfilename": "model.safetensors", "size": 1_234_567_890},
                             {"rfilename": "README.md", "size": 10}]},
            "https://huggingface.co/api/models/org/small-awq": {"safetensors": {"total": 2_000_000_000}},
        }

        def fake_get(url, _token):
            if url not in pages:
                raise urllib.error.HTTPError(url, 404, "not found", {}, None)
            return pages[url]

        monkeypatch.setattr(model_mod, "_http_get_json", fake_get)
        spec = model_mod.fetch_model("org/small-awq", None)
        assert (spec.checkpoint_quant, spec.checkpoint_bytes) == ("awq4", 1_234_567_890)


class TestAPreQuantizedCheckpointIsSizedAsStored:
    def test_its_weights_are_its_size_on_disk(self):
        v = estimate_vram(ergo(), "mxfp4", "fp16", 8192, 1, 1)
        assert v.weights_gb == pytest.approx(ERGO_BYTES / GIB, rel=1e-6)

    def test_ergo_fits_one_8_gpu_node_without_any_flag(self, new_model):
        code, out, err = new_model([], ergo())
        assert code == 0, out + err
        assert "Fits no node" not in out
        assert re.search(r"(p5e|p5en|p6-b300)\.48xlarge", out), out
        assert "gpuCount: 8" in out

    def test_the_format_is_named_in_the_output(self, new_model):
        _, out, _ = new_model([], ergo())
        assert "mxfp4" in out
        assert "quantization:" not in _manifest(out), "vLLM reads the format from the checkpoint"

    def test_naming_its_own_format_changes_nothing(self, new_model):
        named, default = new_model(["--quant", "mxfp4"], ergo())[1], new_model([], ergo())[1]
        assert _manifest(named) == _manifest(default) and _manifest(default)

    @pytest.mark.parametrize("other", ["int4", "bf16", "fp8"])
    def test_another_format_is_refused(self, new_model, other):
        code, _, err = new_model(["--quant", other], ergo())
        assert code == 1
        assert "already quantized" in err and "mxfp4" in err

    def test_when_it_does_not_fit_no_quantization_is_suggested(self, new_model):
        huge = ergo()
        huge.checkpoint_bytes = 30_000 * 10 ** 9      # larger than any group of nodes
        code, out, _ = new_model([], huge)
        assert "Fits no node" in out
        assert "--quant" not in out.split("Fits no node", 1)[1]

    def test_a_group_of_nodes_offers_no_quantization_either(self, new_model):
        large = ergo()
        large.checkpoint_bytes = 3_000 * 10 ** 9      # larger than one node, not than a group
        code, out, err = new_model([], large)
        assert code == 0, out + err
        assert _kind(out) == "MultiNodeEndpoint" and "--quant" not in out

    def test_an_unknown_format_needs_a_quant_flag(self, new_model):
        spec = llama()
        spec.checkpoint_quant_method = "mystery"
        code, _, err = new_model([], spec)
        assert code == 1 and "mystery" in err and "--quant" in err

    def test_an_unknown_format_is_sized_as_the_user_says(self, new_model):
        spec = llama()
        spec.checkpoint_quant_method = "mystery"
        code, out, err = new_model(["--quant", "int4"], spec)
        assert code == 0, out + err


class TestTheManifestCarriesWhatWasSized:
    def test_fp8_on_an_unquantized_checkpoint_is_quantized_when_loading(self, new_model):
        code, out, err = new_model(["--quant", "fp8"], llama())
        assert code == 0, out + err
        assert re.search(r"^  quantization: fp8\b", _manifest(out), flags=re.M)

    def test_an_fp8_kv_cache_reaches_vllm(self, new_model):
        _, out, _ = new_model(["--kv-quant", "fp8"], llama())
        assert re.search(r"^  kvCacheDtype: fp8\b", _manifest(out), flags=re.M)

    def test_bf16_sizing_adds_no_flag(self, new_model):
        _, out, _ = new_model([], llama())
        assert "quantization:" not in _manifest(out) and "kvCacheDtype:" not in _manifest(out)
        assert "--quantization" not in _extra_args(out) and "--kv-cache-dtype" not in _extra_args(out)

    @pytest.mark.parametrize("quant", ["int4", "awq4", "gptq4", "nf4", "int8", "mxfp4"])
    def test_a_precision_vllm_cannot_make_when_loading_is_a_what_if(self, new_model, quant):
        code, out, err = new_model(["--quant", quant], llama())
        assert code == 0, out + err
        assert "what-if" in out and "pre-quantized checkpoint" in " ".join(w for w in out.split() if w != "│")

    @pytest.mark.parametrize("quant", ["int4", "awq4", "gptq4", "nf4", "int8", "mxfp4"])
    def test_and_is_never_deployed(self, new_model, quant, monkeypatch):
        from recommend_instance import gitops
        monkeypatch.setattr(gitops, "deploy_model", lambda *a, **k: pytest.fail("deployed"))
        code, _, err = new_model(["--quant", quant, "--deploy", "--yes"], llama())
        assert code == 1
        assert "pre-quantized checkpoint" in err

    def test_an_int8_kv_cache_is_never_deployed(self, new_model):
        code, _, err = new_model(["--kv-quant", "int8", "--deploy", "--yes"], llama())
        assert code == 1 and "kv" in err.lower()


class TestWhatWouldFit:
    def test_an_unquantized_model_is_offered_fp8_first_which_deploys(self, new_model):
        # Too large for one node at bf16: a group of nodes is recommended, and
        # the single-node alternatives are listed next to it.
        _, out, _ = new_model(["--seq", "8192"], llama(params_b=1100))
        assert _kind(out) == "MultiNodeEndpoint"
        _, out, _ = new_model(["--seq", "8192", "--verbose"], llama(params_b=1100))
        assert "one copy of the model across" in out
        tail = out.split("┌─ On one node", 1)[1]
        first = next(ln for ln in tail.splitlines() if "✓" in ln)
        assert "--quant fp8" in first

    def test_int4_is_marked_as_needing_an_int4_checkpoint(self, new_model):
        _, out, _ = new_model(["--seq", "8192"], llama(params_b=3000))
        # The no-fit table, or the Cheaper line next to a group of nodes.
        rows = [ln for ln in out.splitlines() if "--quant int4" in ln and "Re-run:" not in ln]
        assert rows
        for line in rows:
            assert "int4 checkpoint" in line, line

    def test_the_rerun_line_only_names_a_flag_that_deploys(self, new_model):
        _, out, _ = new_model(["--seq", "8192"], llama(params_b=3000))
        rerun = [ln for ln in out.splitlines() if "Re-run:" in ln]
        assert all("--quant int4" not in ln for ln in rerun), rerun

    def test_the_json_says_what_the_checkpoint_holds(self, new_model):
        _, out, _ = new_model(["--json"], ergo())
        doc = json.loads(out[out.index("{"):])
        assert doc["request"]["weight_quant"] == "mxfp4"
        assert doc["model"]["checkpoint_quant"] == "mxfp4"
        assert doc["model"]["checkpoint_bytes"] == ERGO_BYTES
