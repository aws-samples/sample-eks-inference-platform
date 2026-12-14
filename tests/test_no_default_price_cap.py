"""new-model has no price cap unless --max-price sets one.

Live (2026-12-07): with a default cap of $20/hr, Ergo (from $63/hr) showed only
the cheapest type and no table: every option was "over budget", and those
are listed only with --verbose. The table shows every type the model fits
on, cheapest first; --max-price still flags the ones above a ceiling.
"""
from __future__ import annotations

import json

from recommend_instance import catalog
from test_recipe_gpu_types import ergo, new_model  # noqa: F401  (fixtures)

# us-west-2, 2026-12-06: H200 (p5e, p5en) and B300 offered, no B200 capacity.
OREGON = frozenset(i.name for i in catalog.INSTANCES if i.name != "p6-b200.48xlarge")


def _table(out: str) -> list[str]:
    """The instance column of the options table (the pick included), top to bottom."""
    lines = [ln.lstrip("│ ") for ln in out.splitlines()]
    start = next(i for i, ln in enumerate(lines) if ln.split()[:1] == ["Instance"])
    rows = []
    for ln in lines[start + 1:]:
        if not ln.strip() or ln.startswith("└"):
            break
        rows.append(ln.replace("→", "").split()[0])
    return rows


def test_without_max_price_every_fitting_type_is_listed(new_model):  # noqa: F811
    code, out, err = new_model([], ergo(), OREGON)
    assert code == 0, out + err
    assert "exceeds --max-price" not in out and "over budget" not in out
    assert {"p5e.48xlarge", "p6-b300.48xlarge"} <= set(_table(out)), out


def test_max_price_still_flags_what_is_above_it(new_model):  # noqa: F811
    code, out, _ = new_model(["--max-price", "20"], ergo(), OREGON)
    assert code == 0 and "exceeds --max-price $20.00/hr" in " ".join(w for w in out.split() if w != "│")
    assert "the default" not in out


def test_the_json_says_no_cap(new_model):  # noqa: F811
    code, out, _ = new_model(["--json"], ergo(), OREGON)
    assert code == 0
    assert json.loads(out[out.index("{"):])["request"]["max_price"] is None
