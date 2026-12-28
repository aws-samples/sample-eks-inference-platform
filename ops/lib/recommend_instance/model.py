"""Model metadata: resolve architecture and parameter count from HuggingFace."""

from __future__ import annotations

import http.client
import json
import re
import ssl
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from . import arch, mistral_params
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
    chat_markers:            tuple[str, ...] | None = None   # parsers.MARKERS in the chat template
    recipe_base:             str = ""        # the card's base model whose recipe fits (recipe_base)
    pipeline_tag:            str = ""        # Hugging Face's task for the model
    # "mistral": the checkpoint is in Mistral's own format (params.json,
    # consolidated-*.safetensors, tekken.json); vLLM reads it with
    # --config-format/--tokenizer-mode/--load-format mistral. "": config.json.
    checkpoint_format:       str = ""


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


def weight_files(names: list[str]) -> list[str]:
    """The .safetensors files vLLM loads: those at the top of the repo (gpt-oss
    ships its weights again under original/). A Mistral repo can hold them
    twice, as consolidated*.safetensors and as Hugging Face shards; vLLM loads
    the shards unless the repo has only the consolidated files."""
    tops = sorted(n for n in names if n.endswith(".safetensors") and "/" not in n)
    shards = [n for n in tops if not n.startswith("consolidated")]
    return shards or tops


def _checkpoint_facts(model_id: str, token: str | None, files: list[str], num_experts: int):
    """The checkpoint's parameters by role and its weight format, from its
    safetensors headers (checkpoint.py); None when they cannot be read."""
    from . import checkpoint
    return checkpoint.read_checkpoint(model_id, weight_files(files), token, _SSL_CONTEXT, num_experts)


def _checkpoint_bytes(model_id: str, token: str | None) -> int:
    """Size on disk of a checkpoint's weights: the sum of the repo's
    *.safetensors files (what a node downloads and holds), else the safetensors
    index's total_size (deepseek-ai/DeepSeek-V3's index says 1.369 TB for 688.6
    GB of files). 0 if unknown."""
    try:
        info = _http_get_json(HF_API.format(model_id) + "?blobs=true", token)
        chosen = set(weight_files([str(s.get("rfilename", "")) for s in info.get("siblings") or []]))
        files = sum(int(s.get("size") or 0) for s in info.get("siblings") or [] if s.get("rfilename") in chosen)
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


MAX_TEMPLATE_BYTES = 1_000_000       # the largest templates seen are ~20 KB


def _http_get_text(url: str, token: str | None, limit: int) -> str | None:
    """A text file of at most `limit` bytes, or None (absent, too large, unreadable)."""
    req = urllib.request.Request(url, headers={"User-Agent": "recommend-instance/1.0"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=15, context=_SSL_CONTEXT) as resp:
            raw = resp.read(limit + 1)
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException):
        return None
    return raw.decode("utf-8", errors="replace") if len(raw) <= limit else None


def _template_text(value) -> str | None:
    """tokenizer_config.json's chat_template: a string, or a list of named ones."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [t.get("template") for t in value if isinstance(t, dict) and isinstance(t.get("template"), str)]
        return "\n".join(parts) if parts else None
    return None


def _tokens_of(cfg: dict) -> tuple[str, ...]:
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


def tokenizer_facts(model_id: str, token: str | None,
                    files: set[str]) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None]:
    """(special tokens, chat-template markers) from tokenizer_config.json and,
    when that has no template, chat_template.jinja. Either is None when it
    cannot be read (unknown, not "none"). The template is searched for fixed
    strings only (parsers.MARKERS), never rendered."""
    from .parsers import template_markers
    try:
        cfg = _http_get_json(HF_RAW_TOKENIZER_CONFIG.format(model_id), token)
    except Exception:  # noqa: BLE001 - absent, gated or unreachable: unknown
        cfg = None
    if not isinstance(cfg, dict):
        cfg = None
    template = _template_text(cfg.get("chat_template")) if cfg else None
    if template is None and "chat_template.jinja" in files:
        template = _http_get_text(HF_RAW_FILE.format(model_id, "chat_template.jinja"), token, MAX_TEMPLATE_BYTES)
    return (_tokens_of(cfg) if cfg is not None else None), template_markers(template)


def special_tokens(model_id: str, token: str | None) -> tuple[str, ...] | None:
    """The special tokens the model's tokenizer declares (tokenizer_config.json:
    added_tokens_decoder and the named bos/eos/... tokens), or None when the
    file cannot be read (unknown, not "none")."""
    return tokenizer_facts(model_id, token, set())[0]


# A card's base_model this relation names does not share the weights' recipe.
_NOT_A_RECIPE_BASE = ("adapter", "merge")


def _shape(cfg: dict) -> tuple:
    if isinstance(cfg.get("text_config"), dict):
        cfg = {**cfg, **cfg["text_config"]}
    heads = arch._int(cfg, "num_attention_heads", "n_head")
    return ((cfg.get("architectures") or [""])[0], arch.num_layers(cfg), arch._int(cfg, "hidden_size", "n_embd"),
            heads, arch._int(cfg, "num_key_value_heads", default=heads), arch._int(cfg, "vocab_size"),
            arch._int(cfg, "intermediate_size"), arch._int(cfg, "moe_intermediate_size"),
            arch.moe(cfg, params=1).experts)


def recipe_base(model_id: str, info: dict, cfg: dict, token: str | None) -> str:
    """The model card's base model, when its recipe fits this model: one model
    with a valid id, not an adapter or a merge, of the same architecture and
    shape (its own config.json). "" otherwise. The card is external data:
    nothing but the id is taken from it."""
    from .paths import is_valid_hf_model_id
    card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    base = card.get("base_model")
    if isinstance(base, list):
        base = base[0] if len(base) == 1 else None
    if (not isinstance(base, str) or base == model_id or not is_valid_hf_model_id(base)
            or card.get("base_model_relation") in _NOT_A_RECIPE_BASE):
        return ""
    try:
        base_cfg = _http_get_json(HF_RAW_CONFIG.format(base), token)
    except Exception:  # noqa: BLE001 - gated, absent or unreachable: no base
        return ""
    if not isinstance(base_cfg, dict) or _shape(base_cfg) != _shape(cfg):
        return ""
    return base


def _no_config_reason(files: list[str]) -> str:
    """What a repo without config.json holds, from its file names, and what to do."""
    names = [f.rsplit("/", 1)[-1] for f in files]
    if any(n.endswith(".gguf") for n in names):
        return "it holds GGUF files, a converted copy. Point new-model at the source model the GGUF was made from."
    if any(n.endswith(".onnx") for n in names):
        return "it holds ONNX files, a converted copy. Point new-model at the source model it was exported from."
    return "new-model sizes a model from its config.json (the Hugging Face transformers format)."


# Formats the headers name better than a config (two values per byte + scales).
FP4_FORMATS = ("nvfp4", "mxfp4")
HEADER_FORMATS = (*FP4_FORMATS, "fp8")
# A dense model whose checkpoint holds this share or more that no text token
# reads (a vision tower, lookup tables, draft heads) is sized by what is read.
_DENSE_UNREAD_SHARE = 0.05


def _active_and_experts(cfg: dict[str, Any], params: int, facts, is_moe: bool, num_experts: int,
                        active_experts: int) -> tuple[int, int]:
    """(parameters one token reads, 0: all of them; parameters of all routed
    experts). From the checkpoint's tensors when they were read, else from the
    config's expert sizes (arch.moe)."""
    if facts is not None and is_moe and facts.expert_params:
        return facts.active_params(num_experts, active_experts), facts.expert_params
    if facts is not None and not is_moe and facts.total_params:
        unread = facts.lookup_params + facts.side_params
        return (facts.always_params, 0) if unread >= _DENSE_UNREAD_SHARE * facts.total_params else (0, 0)
    if not is_moe:
        return 0, 0
    moe_facts = arch.moe(cfg, params)
    return moe_facts.active_params, moe_facts.expert_params


def _stop_if_not_served(model_id: str, token: str | None, info: dict | None = None,
                        architecture: str = "") -> None:
    """Exit with what the model is when its Hugging Face task is one the
    platform does not serve (tasks.py); the repo's API entry is read when
    `info` is not given (it answers for a gated repo too)."""
    from .tasks import refusal
    if info is None:
        try:
            info = _http_get_json(HF_API.format(model_id), token)
        except Exception:  # noqa: BLE001 - unknown: the caller says what it knows
            return
    if isinstance(info, dict):
        message = refusal(model_id, str(info.get("pipeline_tag") or ""), architecture)
        if message:
            sys.exit(message)


def _read_config(model_id: str, token: str | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """(config, params.json): the model's config.json, or for a checkpoint in
    Mistral's own format its params.json as config.json keys (and params.json
    itself, None otherwise). Exits with what the repo is when it has neither."""
    try:
        return _http_get_json(HF_RAW_CONFIG.format(model_id), token), None
    except urllib.error.HTTPError as e:
        if e.code == 401:
            _stop_if_not_served(model_id, token)
            sys.exit(f"error: {model_id} was not found on Hugging Face, or it is gated or private "
                     f"(Hugging Face answers both the same without a token). If it is gated: accept its "
                     f"terms on huggingface.co, set HF_TOKEN=hf_... and retry.")
        if e.code != 404:
            sys.exit(f"error: failed to fetch config.json for {model_id}: {e}")
    except urllib.error.URLError as e:
        sys.exit(f"error: network failure fetching {model_id}: {e.reason}")
    except ValueError:
        sys.exit(f"error: unexpected reply from Hugging Face for {model_id}: its config.json is not JSON. "
                 f"Check the model id (org/name).")
    # No config.json: tell "no such model" from "a model in another format".
    try:
        info = _http_get_json(HF_API.format(model_id), token)
    except Exception:
        sys.exit(f"error: model {model_id!r} not found on HuggingFace.")
    files = [str(s.get("rfilename", "")) for s in info.get("siblings") or []]
    _stop_if_not_served(model_id, token, info)
    if "params.json" not in files:
        sys.exit(f"error: {model_id} exists on HuggingFace but has no config.json: {_no_config_reason(files)}")
    try:
        params = _http_get_json(HF_RAW_FILE.format(model_id, "params.json"), token)
    except (urllib.error.URLError, ValueError) as e:
        sys.exit(f"error: {model_id} is in Mistral's own format, and its params.json could not be read: {e}")
    if not isinstance(params, dict):
        sys.exit(f"error: {model_id}: its params.json is not a JSON object.")
    return mistral_params.to_config(params), params


_ARCHITECTURE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")      # a Python class name


def _architecture(model_id: str, cfg: dict) -> str:
    """The config's first architecture, "" when it names none. External data
    that is written into the manifest: anything but a class name is refused."""
    names = cfg.get("architectures")
    if not names:
        return ""
    name = names[0] if isinstance(names, list) else None
    if not isinstance(name, str) or not _ARCHITECTURE.fullmatch(name):
        sys.exit(f"error: {model_id}: the architecture in its config.json is not a valid name.")
    return name


def fetch_model(model_id: str, token: str | None) -> ModelSpec:
    """Resolve model architecture + parameter count from HuggingFace."""
    print(f"  Fetching {model_id} from HuggingFace...", end="", flush=True,
          file=sys.stderr)
    warnings: list[str] = []

    # 1. config.json — canonical source of architecture (params.json for a
    # checkpoint in Mistral's own format).
    cfg, mistral = _read_config(model_id, token)

    _architecture(model_id, cfg)        # checked before a nested text config replaces it

    # Some multi-modal models nest the text config.
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        warnings.append("multi-modal model; using text_config for sizing")
        cfg = {**cfg, **cfg["text_config"]}

    architecture = _architecture(model_id, cfg)

    # arch._int: the first key with a positive number (configs write null or
    # leave keys out; both mean "not stated").
    num_layers   = arch.num_layers(cfg)
    hidden_size  = arch._int(cfg, "hidden_size", "n_embd")
    num_heads    = arch._int(cfg, "num_attention_heads", "n_head")
    if not (num_layers and hidden_size and num_heads):
        _stop_if_not_served(model_id, token, architecture=architecture)
        sys.exit(f"error: {model_id} ({architecture or 'unknown'}): its config.json has no attention heads, layers or hidden "
                 f"size the sizing needs. new-model sizes attention-based transformer models; state-space "
                 f"models such as Mamba are not supported by its sizing.")
    vocab_size   = arch._int(cfg, "vocab_size", default=32000)
    num_kv_heads = arch._int(cfg, "num_key_value_heads", default=num_heads)
    head_dim     = arch._int(cfg, "head_dim", default=hidden_size // num_heads)
    max_position = arch.context_window(cfg)
    intermediate = arch._int(cfg, "intermediate_size", default=4 * hidden_size)

    # MoE detection (arch.moe knows each family's names, DeepSeek's n_routed_experts too).
    routing        = arch.moe(cfg, params=1)
    num_experts, active_experts = routing.experts, routing.active
    is_moe         = num_experts > 1

    # 2. Parameter count — try HF's reported safetensors total first.
    params: int | None = None
    gated = False
    files: set[str] = set()
    info: dict[str, Any] = {}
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

    # The checkpoint itself: its tensors say what one token reads and how the
    # weights are stored (checkpoint.py). None: sized from the config as before.
    facts = _checkpoint_facts(model_id, token, sorted(files), num_experts)
    if facts is not None and facts.total_params > 1_000_000:
        params = facts.total_params

    # A Mistral-format checkpoint: Hugging Face counts no parameters; its name states them.
    if not params and mistral is not None and arch.named_total_params(model_id):
        params = int(arch.named_total_params(model_id))
        warnings.append("parameter count from the model's name (Hugging Face counts none for this format)")

    params_known = bool(params)       # from Hugging Face or the name, not the estimate below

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
    ckpt_bytes = _checkpoint_bytes(model_id, token) if ckpt_method or mistral is not None else 0
    if mistral is not None and not ckpt_quant and not params_known:
        warnings.append("neither Hugging Face nor the name states the parameter count: the checkpoint's "
                        "precision is unknown; pass --quant with it (e.g. --quant int4)")
    elif mistral is not None and not ckpt_quant:
        # No size class in params.json (NemoChonk; Large 4's mixed precision):
        # the headers' format, else the checkpoint's bits per parameter. vLLM
        # serves it as stored.
        stored = facts.weight_format if facts is not None and facts.weight_format in HEADER_FORMATS else ""
        ckpt_quant = stored or mistral_params.size_class(mistral, ckpt_bytes, params)
        ckpt_method = ckpt_method or ("mistral" if ckpt_quant else "")
    if ckpt_method and facts is not None and facts.weight_format in FP4_FORMATS:
        # A 4-bit float checkpoint the config calls int4 (compressed-tensors,
        # ModelOpt) or names by its other layers (DeepSeek-V4.1: fp8, its
        # experts MXFP4): the headers say which.
        ckpt_quant = facts.weight_format
    if ckpt_method and not ckpt_bytes:
        warnings.append(f"checkpoint is quantized ({ckpt_method}) but its size on disk is unknown; "
                        f"sizing from the parameter count")

    active, experts = _active_and_experts(cfg, params, facts, is_moe, num_experts, active_experts)
    tokens, markers = tokenizer_facts(model_id, token, files)
    info = info if isinstance(info, dict) else {}
    base = recipe_base(model_id, info, cfg, token)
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
        special_tokens=tokens,
        chat_markers=markers,
        recipe_base=base,
        pipeline_tag=str(info.get("pipeline_tag") or ""),
        rope_scaled=_rope_scaled(cfg),
        attn=arch.attention(cfg),
        active_params=int(arch.reconcile_active(active, arch.named_active_params(model_id))) if active else 0,
        expert_params=experts,
        gated=gated,
        checkpoint_format="mistral" if mistral is not None else "",
    )
