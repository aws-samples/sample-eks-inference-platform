"""The GPU memory floor new-model writes lets the GPU it chose.

minVramPerGpuGiB (a node-affinity rule on Karpenter's instance-gpu-memory)
was the model's per-GPU need plus 15%, while the fit check allowed 10%: for
gpt-oss-120b new-model chose a p5.4xlarge (1 x H100, 80 GB) and wrote 83 GiB,
so its pod never scheduled (us-west-2, 2026-12-06). The floor is now at most
the chosen GPU's memory, as Karpenter sees it.
"""
from __future__ import annotations


from pathlib import Path

import pytest

from test_recommender_validation import spec
from test_worker_cpu import new_model  # noqa: F401
from test_recommender_flags_honoured import _manifest

ROOT = Path(__file__).resolve().parents[1]


def gpu_memory_mib_needed(min_vram_gib: int) -> int:
    """The RGD's rule: instance-gpu-memory Gt ((min - 1) * 1024 - 1)."""
    rgd = (ROOT / "platform/config/kro/vllm-endpoint.yaml").read_text(encoding="utf-8")
    assert "(schema.spec.minVramPerGpuGiB - 1) * 1024) - 1" in rgd
    return (min_vram_gib - 1) * 1024 - 1


# Karpenter's instance-gpu-memory for these GPUs (MiB).
KARPENTER_MIB = {"p5.4xlarge": 81920, "p5.48xlarge": 81920, "p5e.48xlarge": 144384}


@pytest.mark.parametrize("model, instance", [("openai/gpt-oss-120b", "p5.4xlarge")])
def test_the_chosen_gpu_passes_the_floor(new_model, model, instance):  # noqa: F811
    # Live, the recipe's Eagle3 draft (1,573,765,896 bytes) came on top: ~72 GB
    # per GPU, the most the fit check allows on 80 GB. Offline there is no site
    # recipe, so the same bytes go into the checkpoint.
    import dataclasses
    m = spec(model)
    m = dataclasses.replace(m, checkpoint_bytes=m.checkpoint_bytes + 1_000_000_000)   # just inside the fit
    code, out, err = new_model(["--instance-type", instance], m)
    assert code == 0, out + err
    floor = _manifest(out)["spec"]["minVramPerGpuGiB"]
    assert KARPENTER_MIB[instance] > gpu_memory_mib_needed(floor), (floor, instance)
