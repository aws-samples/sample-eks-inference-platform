"""A data-parallel-only layout names tensorParallelSize: 1.

Found on bench, 2026-12-19: NemoChonk-Nano-95B-A7B-Preview on p5en.48xlarge
(the recipe's H200 layout, DP8: one engine per GPU) was written as gpuCount 8,
dataParallelSize 8 and no tensorParallelSize. Every serving kind reads a
missing tensorParallelSize as gpuCount, so vLLM started with TP8 x DP8 on 8
GPUs and every worker failed ("DP adjusted local rank 48 is out of bounds for
8 devices").

The manifest must say what the RGD needs: the TP it resolves times DP is the
pod's GPU count.
"""
# ruff: noqa: F811  (new_model is a fixture imported from test_deployed_layout)
from __future__ import annotations

import dataclasses

import pytest

from recommend_instance import render
from test_deployed_layout import _manifest, new_model  # noqa: F401
from test_recipe_gpu_types import ergo


def _rgd_tp(spec: dict) -> int:
    """--tensor-parallel-size as the RGDs render it (vllm-endpoint.yaml)."""
    tp = spec.get("tensorParallelSize", 0)
    return tp if tp > 0 else spec["gpuCount"]


@pytest.fixture
def layout_as(monkeypatch):
    def force(tp: int, dp: int):
        real = render._deployed_for
        monkeypatch.setattr(render, "_deployed_for",
                            lambda *a, **kw: dataclasses.replace(real(*a, **kw), tp=tp, dp=dp))
    return force


@pytest.mark.parametrize("tp, dp", [(1, 8), (2, 4), (4, 2), (8, 1)])
def test_the_rgd_runs_the_layout_on_the_pods_gpus(new_model, layout_as, tp, dp):
    layout_as(tp, dp)
    spec = _manifest(new_model([], ergo()))["spec"]
    assert spec["gpuCount"] == 8
    assert (_rgd_tp(spec), spec.get("dataParallelSize", 1)) == (tp, dp)


def test_dp_only_writes_tp_1(new_model, layout_as):
    layout_as(1, 8)
    spec = _manifest(new_model([], ergo()))["spec"]
    assert spec["tensorParallelSize"] == 1 and spec["dataParallelSize"] == 8


def test_a_single_gpu_model_writes_neither(new_model):
    from test_deployed_layout import qwen7b
    spec = _manifest(new_model([], qwen7b()))["spec"]
    assert spec["gpuCount"] == 1
    assert "tensorParallelSize" not in spec and "dataParallelSize" not in spec


class TestHostMemory:
    """Each data-parallel engine is its own processes (a GPU worker, an engine
    core, an API server; 1.6-9 GiB resident each) and shared memory: measured on
    bench (2026-12-19), Nano on p5en.48xlarge with DP8 peaked at 144 GiB of host
    memory (50.7 anon, 34.2 shmem, the rest page cache). new-model wrote 63 Gi
    (weights + 4) and the pod was OOMKilled while starting."""

    def test_nanos_dp8_gets_what_it_used(self, new_model, layout_as):
        def memory(tp, dp):
            layout_as(tp, dp)
            return int(_manifest(new_model([], ergo()))["spec"]["workerMemory"].split("Gi")[0])
        one, dp2, dp8 = memory(8, 1), memory(4, 2), memory(1, 8)
        assert (dp2 - one, dp8 - one) == (render.DP_ENGINE_HOST_GIB, 7 * render.DP_ENGINE_HOST_GIB)

    def test_one_engine_is_unchanged(self, new_model):
        from test_deployed_layout import qwen7b
        assert _manifest(new_model([], qwen7b()))["spec"]["workerMemory"] == "19Gi"   # weights + 4, as before

    def test_the_allowance_covers_the_measurement(self):
        weights_gib, measured_peak = 58.9, 144
        assert weights_gib + 4 + 7 * render.DP_ENGINE_HOST_GIB >= measured_peak
