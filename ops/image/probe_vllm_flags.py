"""probe_vllm_flags.py: what one vLLM image's `vllm serve` accepts, as JSON.

Run inside the image (no GPU needed), by ops/image/probe-image.sh:

    python3 probe_vllm_flags.py > flags.json

It prints, on one line starting with RESULT_MARKER, the image's vLLM version,
its CUDA version, every option string `vllm serve`'s own parser accepts
(hidden ones too; never a flag only named in a help text) and, for each option
that takes a JSON config (`--attention-config`, `--speculative-config`, ...),
the keys that config accepts. new-model removes a recipe's option, or a key of one, that the
image it deploys does not accept (ops/lib/recommend_instance/image_check.py),
instead of writing a manifest whose pod stops at argument parsing.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import os
import sys

RESULT_MARKER = "PROBE_RESULT "
SERVE_PROG = "vllm serve"


def _cpu_platform() -> None:
    """vLLM picks the device while it builds its parser; with no GPU here it
    finds none. Its CPU platform lets the parser build: the options are the
    same on every device."""
    import vllm.platforms as platforms
    from vllm.platforms.cpu import CpuPlatform
    platforms._current_platform = CpuPlatform()


def _options() -> list[str]:
    """The option strings of the parser `vllm serve --help=all` builds."""
    from vllm.entrypoints.cli.main import main as vllm_main
    _cpu_platform()
    parsers: list[argparse.ArgumentParser] = []
    init = argparse.ArgumentParser.__init__

    def recording_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        parsers.append(self)

    argparse.ArgumentParser.__init__ = recording_init
    sys.argv = ["vllm", "serve", "--help=all"]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            vllm_main()
    except SystemExit as e:
        if e.code not in (0, None):
            sys.exit(f"vllm serve --help=all failed ({e.code})")
    finally:
        argparse.ArgumentParser.__init__ = init
    serve = [p for p in parsers if p.prog == SERVE_PROG]
    if not serve:
        sys.exit(f"no {SERVE_PROG!r} parser was built (saw: {sorted({p.prog for p in parsers})})")
    return sorted(o for o in serve[-1]._option_string_actions if o.startswith("--"))


def _fields(cls) -> list[str]:
    if dataclasses.is_dataclass(cls):
        return sorted(f.name for f in dataclasses.fields(cls))
    for attr in ("model_fields", "__pydantic_fields__"):
        found = getattr(cls, attr, None)
        if isinstance(found, dict):
            return sorted(found)
    return []


def _config_keys(options: list[str]) -> dict[str, list[str]]:
    """`--foo-bar-config` takes vllm.config.FooBarConfig as JSON: its fields."""
    import vllm.config as config
    by_lower = {n.lower(): n for n in dir(config)}     # --kv-transfer-config: KVTransferConfig
    keys = {}
    for opt in options:
        if not opt.endswith("-config"):
            continue
        name = by_lower.get(opt[2:].replace("-", "").lower())
        cls = getattr(config, name, None) if name else None
        fields = _fields(cls) if cls is not None else []
        if fields:
            keys[opt] = fields
    return keys


def main() -> None:
    import vllm
    options = _options()
    print(RESULT_MARKER + json.dumps({
        "vllm_version": getattr(vllm, "__version__", ""),
        "vllm_commit": os.environ.get("VLLM_BUILD_COMMIT", ""),
        "cuda_version": os.environ.get("CUDA_VERSION", ""),
        "options": options,
        "config_keys": _config_keys(options),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
