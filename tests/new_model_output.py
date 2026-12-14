"""Reading new-model's default output in tests. Not conftest.py: a second
conftest.py would make `from conftest import ...` ambiguous."""
from __future__ import annotations

import yaml


def manifest_text(out: str) -> str:
    """The first manifest printed between two rules (--show-manifest,
    --verbose, or --deploy before it asks), as text."""
    lines = out.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("── workloads/"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("────"))
    return "\n".join(lines[start + 1:end])


def manifest(out: str) -> dict:
    return yaml.safe_load(manifest_text(out))


def tip(out: str, start: str) -> str:
    """A › tip that starts with `start`, its command line included, as one line."""
    lines = out.splitlines()
    i = next(i for i, ln in enumerate(lines) if ln.startswith(f"› {start}"))
    text = [lines[i][2:]]
    for ln in lines[i + 1:]:
        if not ln.startswith("  ") or ln.startswith(("› ", "│")):
            break
        text.append(ln.strip())
    return " ".join(text)
