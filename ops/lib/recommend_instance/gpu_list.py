"""The GPU types a manifest runs on as written (gpuNames).

Without --instance-type the manifest pins no instance: Karpenter launches the
cheapest available node with one of the GPU types gpuNames lists. A type is
listed when its option renders the same manifest as the pick, apart from the
GPU lines themselves: the same GPU count, layout, flags (a recipe's per-GPU
page may add its own), environment, CPU and memory. So a node of any listed
type runs the model exactly as the manifest says, and a type sold out in the
cluster's zones does not leave the pod Pending while another is for sale
(NemoChonk-Nano pinned to p5.4xlarge, bench, 2026-12-19).

Only options that are usable (the speed floor) and not blocked, with the same
speculative decoding, and costing at most MAX_FLOOR_PREMIUM times the
cheapest listed: Karpenter takes the cheapest it can get, so every listed
type is one the operator may pay for. The recommendation is the cheapest
listed: the node Karpenter launches when it has capacity.
"""
from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from typing import Callable

from .catalog import INSTANCES, region_offers
from .recipes import gpu_name
from .scaling import MAX_FLOOR_PREMIUM

_GPU_LINES = ("  gpuNames:", "  minVramPerGpuGiB:")
_COMMENT = re.compile(r"\s+#\s.*$")


@dataclass(frozen=True)
class GpuList:
    names: tuple[str, ...]      # Karpenter GPU names, cheapest first
    cheapest: object            # choice.Candidate: the recommendation (see same_manifest)
    min_vram_gb: float          # the smallest listed GPU's memory (caps minVramPerGpuGiB)


def comparable(body: str) -> tuple[str, ...]:
    """A manifest without the lines that name its GPU type, and without
    comments (which name GPUs and where values came from)."""
    return tuple(_COMMENT.sub("", ln) for ln in body.splitlines() if not ln.startswith(_GPU_LINES))


def _eligible(c, base) -> bool:
    o = c.option
    return (c.group is None and c.fleet is None and c.usable and not any(c.blocked)
            and o.total_gpus == base.total_gpus and bool(o.speculative) == bool(base.speculative))


def same_manifest(kind: str, model, vram, pick, cands: list, args: argparse.Namespace,
                  render: Callable) -> GpuList:
    """The GPU types whose options render the pick's manifest (render is
    render.build_endpoint_yaml), and the cheapest of their options."""
    base = pick.option
    plain = argparse.Namespace(**{**vars(args), "manifest_gpus": ()})

    def manifest(option) -> tuple[str, ...]:
        return comparable(render(kind, model, vram, option, plain)[2])

    want = manifest(base)
    same = [pick] + [c for c in cands if c is not pick and _eligible(c, base) and manifest(c.option) == want]
    floor = min(c.price_usd_h for c in same)
    listed = sorted((c for c in same if c.price_usd_h <= floor * MAX_FLOOR_PREMIUM), key=lambda c: c.price_usd_h)
    names = tuple(dict.fromkeys(gpu_name(c.instance.gpu) for c in listed))
    # Karpenter tries the cheapest first; one EC2 sells mostly as Capacity
    # Blocks fails on demand and it moves on. The recommendation names the
    # node it launches then (a reserved Capacity Block still serves the type).
    launched = next((c for c in listed if not c.instance.needs_capacity_block), listed[0])
    return GpuList(names=names, cheapest=launched, min_vram_gb=min(c.instance.vram_gb for c in listed))


def largest_node(names: tuple[str, ...], need: int, cap: float, prices: dict) -> int:
    """The most GPUs a node may have under --max-price (maxGpusPerNode).

    gpuNames does not bound a node's size: with its small sizes sold out,
    Karpenter moves on to larger nodes of the same GPU (a 1-GPU model on a
    2-GPU g7e.12xlarge, bench, 2026-12-20), up to the largest one. The cap
    is the operator's: the largest GPU count whose cheapest node, for every
    listed type, costs at most --max-price. 0 (no field): no --max-price, or
    every size of every listed type is within it."""
    if math.isinf(cap):
        return 0
    cheapest: dict[tuple[str, int], float] = {}
    for inst in INSTANCES:
        name = gpu_name(inst.gpu)
        price = prices.get(inst.name, inst.price_usd_h)
        if name in names and inst.num_gpus >= need and price is not None and region_offers(inst):
            key = (name, inst.num_gpus)
            cheapest[key] = min(cheapest.get(key, math.inf), price)
    bounds = []
    for name in names:
        sizes = {n: p for (g, n), p in cheapest.items() if g == name}
        within = [n for n, p in sizes.items() if p <= cap]
        if within and len(within) < len(sizes):
            bounds.append(max(within))
    return min(bounds) if bounds else 0
