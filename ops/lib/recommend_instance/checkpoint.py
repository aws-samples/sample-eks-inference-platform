"""What a checkpoint holds, from its safetensors headers.

Every .safetensors file starts with an 8-byte length and a JSON header naming
each tensor, its dtype and its shape. Two ranged requests per shard read them
without downloading the weights. From them:

- the parameters one decoded token reads. config.json cannot say: a token
  reads a few rows of a lookup table (DeepSeek-V4.1's Engram, 189 GiB; Qwen's
  per-layer n-gram embeddings, 38-95 GiB), never a vision tower while it
  writes text, and a draft head (MTP) only for speculative decoding. Sized
  from the config, DeepSeek-V4.1-Flash read 228B parameters per token; its
  card says 16B.
- the weights' format. A 4-bit float checkpoint stores two values per byte
  (U8/I8) next to a scale per group: groups of 16 are NVFP4, of 32 MXFP4.

The embedding and the LM head count as read by every token, as the config-
based estimate did (the throughput fits were made that way): only what that
estimate got wrong changes.

The headers are external data: lengths, dtypes and shapes are checked, and
a header that is not what the format says is not used (the caller then sizes
from the config, as before).
"""

from __future__ import annotations

import http.client
import json
import re
import struct
import threading
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterable

HF_FILE = "https://huggingface.co/{}/resolve/main/{}"
MAX_HEADER_BYTES = 100_000_000          # the format's own limit
MAX_TOTAL_HEADER_BYTES = 400_000_000    # Kimi-K3.1 (2.8T, one tensor per expert): 80 MB
MAX_SHARDS = 512
TIMEOUT_S = 20
WORKERS = 16

# Bytes per element; F4/packed formats are found from their scales below.
DTYPE_BYTES = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
               "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1,
               "F4": 0.5, "F6_E2M3": 0.75, "F6_E3M2": 0.75}
_FORMAT_OF_DTYPE = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8", "F8_E5M2": "fp8",
                    "I8": "int8", "U8": "int8"}

# Roles, by the name's path segments (checked in this order).
_DRAFT = re.compile(r"(^|[._])(mtp|nextn|draft|eagle|markov\w*|diffusion\w*)([._]|$)", re.I)
_SIDE = re.compile(r"(^|[._])(visual|vision\w*|vit|image\w*|audio\w*|sam_model|mm_projector|"
                   r"multi_modal_projector|patch_merger|siglip\w*|whisper\w*)([._]|$)", re.I)
_LOOKUP = re.compile(r"(^|[._])(engram|ngram\w*|ple)([._]|$)", re.I)       # not the token embedding
_EXPERTS = re.compile(r"(^|\.)experts\.", re.I)
_SHARED = re.compile(r"shared", re.I)
# Quantization scales and statistics: part of the bytes, not parameters.
_SCALE = re.compile(r"(_scale(_2|_inv)?|\.scale|_scales|_amax|_scale_denominator|input_scale|weight_zero_point)$")
_INDEX = re.compile(r"(?<=\.)\d+(?=\.)")


@dataclass(frozen=True)
class Tensor:
    name:  str
    dtype: str
    shape: tuple[int, ...]
    count: int = 1             # identical tensors folded into one (layers, experts)


@dataclass(frozen=True)
class Facts:
    total_params:  int         # parameters (a packed 4-bit byte holds two)
    always_params: int         # read by every token: all but the parts below
    expert_params: int         # routed experts, all of them
    lookup_params: int         # n-gram / Engram tables: a few rows per token
    side_params:   int         # vision / audio towers and draft heads
    weight_format: str         # the format most parameters are stored in ("mxfp4", "nvfp4", "fp8", "bf16", ...)

    def active_params(self, experts: int, active: int) -> int:
        """Parameters one decoded token reads with `active` of `experts` routed experts."""
        routed = self.expert_params * active / experts if experts > 0 and active > 0 else self.expert_params
        return int(self.always_params + routed)


def fold(tensors: Iterable[tuple[str, str, tuple[int, ...]]]) -> list[Tensor]:
    """Fold tensors that differ only in a layer or expert index: Kimi's 497,340
    become a few hundred, which is all the summary needs."""
    seen: Counter = Counter()
    for name, dtype, shape in tensors:
        seen[(_INDEX.sub("0", name), dtype, tuple(shape))] += 1
    return [Tensor(n, d, s, c) for (n, d, s), c in seen.items()]


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _scale_of(t: Tensor, by_name: dict[str, list[Tensor]]) -> Tensor | None:
    """The scale tensor stored next to a weight, under any of the quantizers' names,
    with the weight's leading dimensions (folded layers may differ in format:
    Inkling-2-Mini mixes NVFP4 and MXFP4 layers under one folded name)."""
    name = t.name
    for cand in (name + "_scale", re.sub(r"weight(_packed)?$", "weight_scale", name),
                 re.sub(r"weight$", "scale", name), re.sub(r"_blocks$", "_scales", name)):
        if cand == name:
            continue
        for s in by_name.get(cand, ()):
            if s.shape[:-1] == t.shape[:-1] and s.count == t.count:
                return s
        for s in by_name.get(cand, ()):
            if s.shape[:-1] == t.shape[:-1]:
                return s
    return None


def _packed_format(t: Tensor, by_name: dict[str, list[Tensor]]) -> str:
    """'nvfp4' / 'mxfp4' for a byte tensor holding two 4-bit floats per byte, else ''."""
    if t.dtype not in ("U8", "I8") or not t.shape:
        return ""
    scale = _scale_of(t, by_name)
    if scale is None or not scale.shape or scale.shape[-1] <= 0:
        return ""
    group = 2 * t.shape[-1] / scale.shape[-1]
    if group == 16:
        return "nvfp4"
    if group == 32:
        return "mxfp4"
    return ""


def summarize(tensors: list[Tensor], num_experts: int = 0) -> Facts:
    """The checkpoint's parameters by role. `num_experts` (from the config) finds
    experts stored as one 3-D tensor per layer without 'experts' in the name."""
    by_name: dict[str, list[Tensor]] = {}
    for t in tensors:
        by_name.setdefault(t.name, []).append(t)
    roles: Counter = Counter()
    formats: Counter = Counter()
    for t in tensors:
        if _SCALE.search(t.name):
            continue
        fmt = _packed_format(t, by_name)
        params = _numel(t.shape) * (2 if fmt else 1) * t.count
        if _DRAFT.search(t.name) or _SIDE.search(t.name):
            role = "side"
        elif _LOOKUP.search(t.name) and len(t.shape) == 2:
            role = "lookup"
        elif not _SHARED.search(t.name) and (
                _EXPERTS.search(t.name) or (num_experts > 1 and len(t.shape) == 3 and t.shape[0] == num_experts)):
            role = "experts"
        else:
            role = "always"
        roles[role] += params
        if role in ("experts", "always") and len(t.shape) >= 2:
            formats[fmt or _FORMAT_OF_DTYPE.get(t.dtype, "")] += params
    formats.pop("", None)
    return Facts(total_params=int(sum(roles.values())), always_params=int(roles["always"]),
                 expert_params=int(roles["experts"]), lookup_params=int(roles["lookup"]),
                 side_params=int(roles["side"]),
                 weight_format=formats.most_common(1)[0][0] if formats else "")


# --------------------------------------------------------------------------- #
# Reading the headers                                                          #
# --------------------------------------------------------------------------- #

class HeaderError(ValueError):
    """A header that is not what the safetensors format says."""


def parse_header(raw: bytes) -> list[tuple[str, str, tuple[int, ...]]]:
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise HeaderError(f"not JSON: {e}") from None
    if not isinstance(doc, dict):
        raise HeaderError("not a JSON object")
    out = []
    for name, t in doc.items():
        if name == "__metadata__":
            continue
        if not isinstance(t, dict) or t.get("dtype") not in DTYPE_BYTES:
            raise HeaderError(f"tensor {name[:80]!r}: unknown dtype")
        shape = t.get("shape")
        if not isinstance(shape, list) or not all(isinstance(d, int) and 0 <= d < 2 ** 40 for d in shape):
            raise HeaderError(f"tensor {name[:80]!r}: bad shape")
        out.append((str(name), t["dtype"], tuple(shape)))
    return out


def _get(url: str, token: str | None, first: int, last: int, ssl_context) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ai-platform-new-model",
                                               "Range": f"bytes={first}-{last}"})
    if token:
        # Hugging Face only: its redirect to the file store is signed and needs no token.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=TIMEOUT_S, context=ssl_context) as resp:
        return resp.read(last - first + 2)


class _Budget:
    """Header bytes all shards may read together (thread-safe)."""

    def __init__(self, limit: int):
        self._left, self._lock = limit, threading.Lock()

    def take(self, n: int) -> None:
        with self._lock:
            if n > self._left:
                raise HeaderError("the checkpoint's headers exceed the read budget")
            self._left -= n


def read_header(model_id: str, filename: str, token: str | None, ssl_context,
                budget: _Budget | None = None) -> list:
    url = HF_FILE.format(model_id, filename)
    head = _get(url, token, 0, 7, ssl_context)
    if len(head) != 8:
        raise HeaderError("short read")
    (length,) = struct.unpack("<Q", head)
    if not 0 < length <= MAX_HEADER_BYTES:
        raise HeaderError(f"header length {length} out of range")
    if budget is not None:
        budget.take(length)
    raw = _get(url, token, 8, 8 + length - 1, ssl_context)
    if len(raw) != length:
        raise HeaderError("short read")
    return parse_header(raw)


def read_checkpoint(model_id: str, shards: list[str], token: str | None, ssl_context,
                    num_experts: int = 0) -> Facts | None:
    """The checkpoint's Facts from its shards' headers; None when any cannot be
    read (the caller sizes from the config instead)."""
    if not shards or len(shards) > MAX_SHARDS:
        return None
    budget = _Budget(MAX_TOTAL_HEADER_BYTES)
    try:
        with ThreadPoolExecutor(min(WORKERS, len(shards))) as ex:
            headers = list(ex.map(lambda f: fold(read_header(model_id, f, token, ssl_context, budget)), shards))
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, HeaderError, struct.error):
        return None
    return summarize([t for h in headers for t in h], num_experts)
