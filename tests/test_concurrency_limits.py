"""How many sequences one instance runs at once (scaling._max_concurrency_for_option).

From the review (2026-12-05): the KV budget alone allowed 423 sequences of
Qwen2.5-7B on one L40S and 1,610 of Qwen3-30B-A3B on one p5, but vLLM runs at
most max_num_seqs per engine (256, or 1024 on GPUs of 70 GiB or more other than
A100) and queues the rest. And the KV cache is split across tensor-parallel GPUs
only as far as there are KV heads to split (vLLM copies them beyond that); an
MLA latent is not split at all.
"""
from __future__ import annotations

from dataclasses import replace

from recommend_instance import arch, catalog
from recommend_instance.model import ModelSpec
from recommend_instance.recommend import find_options
from recommend_instance.scaling import _max_concurrency_for_option
from recommend_instance.vram import estimate_vram

PRICES = {i.name: i.price_usd_h for i in catalog.INSTANCES}


def option(model, name, tp):
    vram = estimate_vram(model, "bf16", "fp16", 8192, 1, 1, avg_context_len=1024)
    opts = find_options(total_need_gb=vram.total_gb, num_heads=model.num_heads, tp_pin=tp, require_in_cluster=False,
                        safety_margin=0.1, prices=PRICES, max_price=1e9, model=model)
    return next(o for o in opts if o.instance.name == name and o.tp_degree == tp), vram


def spec(kv_heads=4, attn=None, heads=28, layers=28, params=7.6e9, hidden=3584):
    return ModelSpec(model_id="o/m", params=int(params), num_layers=layers, hidden_size=hidden, num_heads=heads,
                     num_kv_heads=kv_heads, head_dim=128, vocab_size=150000, max_position=32768,
                     architecture="X", attn=attn)


def test_vllm_runs_at_most_256_sequences_on_an_l40s():
    o, vram = option(spec(), "g6e.2xlarge", 1)
    assert _max_concurrency_for_option(o, vram, 0.1) == 256


def test_an_h100_engine_runs_up_to_1024():
    o, vram = option(spec(), "p5.48xlarge", 4)      # 28 heads: TP4
    assert _max_concurrency_for_option(o, vram, 0.1) <= 1024


def test_kv_heads_split_only_as_far_as_they_go():
    few = spec(kv_heads=4, heads=32, layers=48, params=30e9, hidden=4096)
    many = replace(few, num_kv_heads=8)
    o4, v4 = option(few, "g6.48xlarge", 8)
    o8, v8 = option(many, "g6.48xlarge", 8)
    # 8 KV heads hold twice the KV of 4 per token but split 8 ways, not 4: per GPU the same
    assert _max_concurrency_for_option(o4, v4, 0.1) == _max_concurrency_for_option(o8, v8, 0.1)


def test_an_mla_latent_is_held_whole_on_every_gpu():
    latent = arch.Attention(full_layers=28, window_layers=0, window=0, elems_per_layer=4608, latent=True)
    full = arch.Attention(full_layers=28, window_layers=0, window=0, elems_per_layer=4608, latent=False)
    m_latent, m_full = spec(kv_heads=8, attn=latent, heads=32), spec(kv_heads=8, attn=full, heads=32)
    ol, vl = option(m_latent, "g6.12xlarge", 4)
    of, vf = option(m_full, "g6.12xlarge", 4)
    cl, cf = _max_concurrency_for_option(ol, vl, 0.1), _max_concurrency_for_option(of, vf, 0.1)
    assert cl * 3 <= cf < 256 or (cf == 256 and cl < 256)   # split 4 ways vs held whole
