"""Shared helpers for tests that extract shell functions from platformctl.

Keeping one copy avoids the same regex drifting across the suite. The module
name is deliberately unique: tests also live beside conftest.py files, and a
generic helper name would resolve to whichever one Python imported first.
"""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def function(name: str) -> str:
    """The body of `name()` from platformctl, including its closing brace."""
    text = (ROOT / "platformctl").read_text(encoding="utf-8")
    match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", text, flags=re.S | re.M)
    assert match, name
    return match.group(0)


def functions(*names: str) -> str:
    """Several platformctl function bodies, concatenated in the order asked."""
    return "".join(function(name) for name in names)