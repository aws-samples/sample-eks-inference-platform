"""Model metadata: resolve architecture and parameter count from HuggingFace."""

from __future__ import annotations

import json
import ssl
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from . import arch
from .catalog import HF_API, HF_RAW_CONFIG, HF_RAW_FILE, HF_RAW_TOKENIZER_CONFIG


def _build_ssl_context() -> ssl.SSLContext:
    """Return an SSL context that works across common macOS Python installs.

    python.org CPython on macOS ships without a linked system CA store; fall
    back to certifi if installed (standard on most dev machines) before giving
    up.
    """
    ctx = ssl.create_default_context()
    if ctx.get_ca_certs():
        return ctx
    try:
        import certifi  # type: ignore
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ctx


_SSL_CONTEXT = _build_ssl_context()


# --------------------------------------------------------------------------- #
# Model metadata                                                              #
# --------------------------------------------------------------------------- #

@dataclass
class ModelSpec:
    model_id:       str
    params:         int            # total parameters (all experts for MoE)
    num_layers:     int
    hidden_size:    int
    num_heads:      int
    num_kv_heads:   int            # == num_heads for MHA, smaller for GQA/MQA
    head_dim:       int
    vocab_size:     int
    max_position:   int
    architecture:   str = ""
    is_moe:         bool = False
    num_experts:    int = 0
    active_experts: int = 0
    warnings:       list[str] = field(default_factory=list)
    # A checkpoint that is already quantized: its size class (a WEIGHT_BYTES
    # label, "" when unquantized or unknown), the quant_method its config.json
    # names, and its size on disk in bytes (0 when unknown).
    checkpoint_quant:        str = ""
    checkpoint_quant_method: str = ""
    checkpoint_bytes:        int = 0
    # config.json names its own modelling code (auto_map): vLLM's Transformers
    # backend can run an architecture its registry does not list.
    has_remote_code:         bool = False
    # config.json extends the window by RoPE scaling (rope_scaling / rope_parameters
    # with a factor): vLLM then accepts a max_model_len above max_position.
    rope_scaled:             bool = False
    # From config.json (arch.py): which layers hold a KV cache and how much
    # (None: every layer full attention, K+V per KV head), and for an MoE the
    # parameters one token reads and those of all routed experts (0: unknown).
    attn:                    "arch.Attention | None" = None
    active_params:           int = 0
    expert_params:           int = 0
    # Hugging Face gates the model (terms to accept): the pod needs a token.
    gated:                   bool = False
    # The tokenizer's special tokens (tokenizer_config.json), or None when they
    # could not be read: decides whether a tool-call parser can start.
    special_tokens:          tuple[str, ...] | None = None


def _bits_label(bits: int, is_float: bool) -> str:
    if bits == 4:
        return "int4"
    if bits == 8:
        return "fp8" if is_float else "int8"
    return ""


def _modelopt_label(algo: str) -> str:
    """The size class of an NVIDIA ModelOpt `quant_algo` (FP8, NVFP4, W4A8_AWQ, ...)."""
    a = algo.upper()
    if "FP4" in a or a.startswith(("W4", "INT4")):
        return "int4"
    if "FP8" in a:
        return "fp8"
    return "int8" if "INT8" in a else ""


def checkpoint_quant_from_config(cfg: dict[str, Any]) -> tuple[str, str]:
    """(size class, quant_method) of a checkpoint's own quantization, from its
    config.json `quantization_config` (or, for NVIDIA ModelOpt checkpoints, the
    one fetch_model reads from hf_quant_config.json). ("", "") for an
    unquantized checkpoint; ("", method) for a method whose bit width cannot be
    read."""
    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict):
        return "", ""
    method = str(qc.get("quant_method") or "").strip().lower()
    if not method:
        return "", ""
    if method == "mxfp4":
        return "mxfp4", method
    if method == "fp8":
        return "fp8", method
    if method == "bitsandbytes":
        return ("nf4" if qc.get("load_in_4bit") else "int8" if qc.get("load_in_8bit") else ""), method
    bits = qc.get("bits") or qc.get("w_bit")
    if method in ("awq", "gptq") and bits in (4, 8):
        return ({"awq": "awq4", "gptq": "gptq4"}[method] if bits == 4 else "int8"), method
    # compressed-tensors, and ModelOpt checkpoints written in its format, name
    # the weights' width per group.
    for group in (qc.get("config_groups") or {}).values():
        weights = (group or {}).get("weights") or {}
        label = _bits_label(int(weights.get("num_bits") or 0), weights.get("type") == "float")
        if label:
            return label, method
    if qc.get("quant_algo"):
        return _modelopt_label(str(qc["quant_algo"])), method
    if isinstance(bits, int):
        return _bits_label(bits, False), method
    return "", method


def _modelopt_quantization(model_id: str, token: str | None) -> dict[str, Any] | None:
    """An NVIDIA ModelOpt checkpoint's quantization from hf_quant_config.json
    (vLLM reads it there when config.json has none), as a quantization_config."""
    try:
        q = (_http_get_json(HF_RAW_FILE.format(model_id, "hf_quant_config.json"), token) or {}).get("quantization")
    except Exception:
        return None
    if not isinstance(q, dict) or not q.get("quant_algo"):
        return None
    return {"quant_method": "modelopt", "quant_algo": str(q["quant_algo"])}


def _checkpoint_bytes(model_id: str, token: str | None) -> int:
    """Size on disk of a checkpoint's weights: the sum of the repo's
    *.safetensors files (what a node downloads and holds), else the safetensors
    index's total_size (deepseek-ai/DeepSeek-V3's index says 1.369 TB for 688.6
    GB of files). 0 if unknown."""
    try:
        info = _http_get_json(HF_API.format(model_id) + "?blobs=true", token)
        # Only the files at the top of the repo: vLLM loads those (gpt-oss also
        # ships its weights again under original/). A Mistral repo holds the
        # weights twice, as consolidated*.safetensors (Mistral's format) and as
        # Hugging Face shards: vLLM loads one of the two.
        tops = [s for s in info.get("siblings") or []
                if str(s.get("rfilename", "")).endswith(".safetensors") and "/" not in str(s.get("rfilename"))]
        shards = [s for s in tops if not str(s["rfilename"]).startswith("consolidated")]
        files = sum(int(s.get("size") or 0) for s in (shards or tops))
        if files > 0:
            return files
    except Exception:
        pass
    try:
        index = _http_get_json(HF_RAW_FILE.format(model_id, "model.safetensors.index.json"), token)
        return int((index.get("metadata") or {}).get("total_size") or 0)
    except Exception:
        return 0


def _http_get_json(url: str, token: str | None) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "recommend-instance/1.0"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=15, context=_SSL_CONTEXT) as resp:
        return json.loads(resp.read().decode())


def _rope_scaled(cfg: dict) -> bool:
    rs = cfg.get("rope_scaling") or cfg.get("rope_parameters")
    if not isinstance(rs, dict):
        return False
    try:
        return float(rs.get("factor") or 1.0) > 1.0
    except (TypeError, ValueError):
        return False


def special_tokens(model_id: str, token: str | None) -> tuple[str, ...] | None:
    """The special tokens the model's tokenizer declares (tokenizer_config.json:
    added_tokens_decoder and the named bos/eos/... tokens), or None when the
    file cannot be read (unknown, not "none")."""
    try:
        cfg = _http_get_json(HF_RAW_TOKENIZER_CONFIG.format(model_id), token)
    except Exception:  # noqa: BLE001 - absent, gated or unreachable: unknown
        return None
    if not isinstance(cfg, dict):
        return None
    found: set[str] = set()
    for entry in (cfg.get("added_tokens_decoder") or {}).values():
        if isinstance(entry, dict) and isinstance(entry.get("content"), str):
            found.add(entry["content"])
    for key, value in cfg.items():
        if key.endswith("_token"):
            content = value.get("content") if isinstance(value, dict) else value
            if isinstance(content, str) and content:
                found.add(content)
    return tuple(sorted(found))


def fetch_model(model_id: str, token: str | None) -> ModelSpec:
    """Resolve model architecture + parameter count from HuggingFace."""
    print(f"  Fetching {model_id} from HuggingFace...", end="", flush=True,
          file=sys.stderr)
    warnings: list[str] = []

    # 1. config.json — canonical source of architecture.
    try:
        cfg = _http_get_json(HF_RAW_CONFIG.format(model_id), token)
    except urllib.error.HTTPError as e:
        if e.code == 401:
            sys.exit(f"error: {model_id} was not found on Hugging Face, or it is gated or private "
                     f"(Hugging Face answers both the same without a token). If it is gated: accept its "
                     f"terms on huggingface.co, set HF_TOKEN=hf_... and retry.")
        if e.code == 404:
            # Distinguish "model doesn't exist" from "model exists but has no
            # config.json" (typical for GGUF-only repos, ONNX exports, etc).
            try:
                _http_get_json(HF_API.format(model_id), token)
                sys.exit(
                    f"error: {model_id} exists on HuggingFace but has no config.json "
                    f"(typical for GGUF/ONNX/quant-only repos). The recommender needs "
                    f"the original transformer config — point to the source HF model "
                    f"instead of the converted artifact."
                )
            except Exception:
                sys.exit(f"error: model {model_id!r} not found on HuggingFace.")
        sys.exit(f"error: failed to fetch config.json for {model_id}: {e}")
    except urllib.error.URLError as e:
        sys.exit(f"error: network failure fetching {model_id}: {e.reason}")
    except ValueError:
        sys.exit(f"error: unexpected reply from Hugging Face for {model_id}: its config.json is not JSON. "
                 f"Check the model id (org/name).")

    # Some multi-modal models nest the text config.
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        warnings.append("multi-modal model; using text_config for sizing")
        cfg = {**cfg, **cfg["text_config"]}

    # arch._int: the first key with a positive number (configs write null or
    # leave keys out; both mean "not stated").
    num_layers   = arch.num_layers(cfg)
    hidden_size  = arch._int(cfg, "hidden_size", "n_embd")
    num_heads    = arch._int(cfg, "num_attention_heads", "n_head")
    if not (num_layers and hidden_size and num_heads):
        arch_name = (cfg.get("architectures") or ["unknown"])[0]
        sys.exit(f"error: {model_id} ({arch_name}): its config.json has no attention heads, layers or hidden "
                 f"size the sizing needs. new-model sizes attention-based transformer models; state-space "
                 f"models such as Mamba are not supported by its sizing.")
    vocab_size   = arch._int(cfg, "vocab_size", default=32000)
    num_kv_heads = arch._int(cfg, "num_key_value_heads", default=num_heads)
    head_dim     = arch._int(cfg, "head_dim", default=hidden_size // num_heads)
    max_position = arch.context_window(cfg)
    intermediate = arch._int(cfg, "intermediate_size", default=4 * hidden_size)
    architecture = (cfg.get("architectures") or [""])[0]

    # MoE detection (arch.moe knows each family's names, DeepSeek's n_routed_experts too).
    routing        = arch.moe(cfg, params=1)
    num_experts, active_experts = routing.experts, routing.active
    is_moe         = num_experts > 1

    # 2. Parameter count — try HF's reported safetensors total first.
    params: int | None = None
    gated = False
    try:
        info = _http_get_json(HF_API.format(model_id), token)
        gated = info.get("gated") not in (None, False, "false", "")
        files = {str(s.get("rfilename", "")) for s in info.get("siblings") or []}
        if not isinstance(cfg.get("quantization_config"), dict) and "hf_quant_config.json" in files:
            qc = _modelopt_quantization(model_id, token)
            if qc:
                cfg = {**cfg, "quantization_config": qc}
        st = info.get("safetensors") or {}
        # Prefer the per-dtype parameter sum when present — it's typically
        # more reliable than `total`. Some models (e.g. Qwen/WebWorld-32B
        # in May 2026) have a wonky `total` field reporting tensor-count
        # rather than parameter-count, so we'd see 676K instead of 32B.
        per_dtype = st.get("parameters", {})
        if isinstance(per_dtype, dict) and per_dtype:
            params_sum = sum(v for v in per_dtype.values() if isinstance(v, int))
            if params_sum > 1_000_000:    # sanity threshold: must be > 1M params
                params = params_sum
        # Fall back to total if parameters block unusable.
        if params is None and "total" in st and isinstance(st["total"], int):
            if st["total"] > 1_000_000:
                params = st["total"]
            else:
                # 'total' is suspiciously small — likely tensor count, not param count.
                warnings.append(
                    f"safetensors.total={st['total']:,} looks wrong for a real LLM; "
                    f"falling back to architectural estimate"
                )
    except Exception:
        pass

    # 3. Fall back to architectural estimate.
    if not params:
        warnings.append("safetensors param count unavailable; using architectural estimate")
        embed = vocab_size * hidden_size
        # Attention: Q (hidden * hidden) + K,V (hidden * num_kv_heads*head_dim) + O (hidden * hidden)
        attn = (2 * hidden_size * hidden_size) + (2 * hidden_size * num_kv_heads * head_dim)
        if is_moe and num_experts > 0:
            # All experts stored in VRAM, all counted in total params.
            ffn = num_experts * (3 * hidden_size * intermediate)
        else:
            ffn = 3 * hidden_size * intermediate  # gated FFN (gate + up + down)
        per_layer = attn + ffn + (2 * hidden_size)  # + layernorms (tiny)
        params = embed + num_layers * per_layer + hidden_size  # final norm

    # 4. A checkpoint that is already quantized is sized from its real size.
    ckpt_quant, ckpt_method = checkpoint_quant_from_config(cfg)
    ckpt_bytes = _checkpoint_bytes(model_id, token) if ckpt_method else 0
    if ckpt_method and not ckpt_bytes:
        warnings.append(f"checkpoint is quantized ({ckpt_method}) but its size on disk is unknown; "
                        f"sizing from the parameter count")

    moe_facts = arch.moe(cfg, params)
    print(" done.", file=sys.stderr)
    return ModelSpec(
        model_id=model_id,
        params=params,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        max_position=max_position,
        architecture=architecture,
        is_moe=is_moe,
        num_experts=num_experts,
        active_experts=active_experts,
        warnings=warnings,
        checkpoint_quant=ckpt_quant,
        checkpoint_quant_method=ckpt_method,
        checkpoint_bytes=ckpt_bytes,
        has_remote_code=bool(cfg.get("auto_map")),
        special_tokens=special_tokens(model_id, token),
        rope_scaled=_rope_scaled(cfg),
        attn=arch.attention(cfg),
        active_params=int(arch.reconcile_active(moe_facts.active_params, arch.named_active_params(model_id)))
        if is_moe else 0,
        expert_params=moe_facts.expert_params if is_moe else 0,
        gated=gated,
    )
