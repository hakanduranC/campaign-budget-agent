"""Comparison with an independent blind second solver (frozen expectations).

A second model solved every scored case from the raw data without seeing the agent's output
(see the provenance block of the answers file). The evaluator compares the funded placements
and the unallocated amount. A difference is a REVIEW: a person should look at the case.
These answers are a second opinion, not ground truth, and the agent never reads them.
"""

import json
from pathlib import Path


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def difference(row_allocations: list[dict], unallocated: float, answer: dict) -> str | None:
    """None when the plans are equal, else a short description of the difference."""
    mine: dict[tuple[str, str], float] = {}
    for a in row_allocations:
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        mine[key] = mine.get(key, 0.0) + float(a["allocation_usd"])
    theirs = {(ad, scope): float(usd) for ad, scope, usd in answer["allocations"]}
    if mine == theirs and abs(float(unallocated) - float(answer["unallocated"])) < 0.005:
        return None

    def show(plan: dict) -> str:
        return ", ".join(f"${usd:g} on {ad} in {scope}" for (ad, scope), usd in sorted(plan.items())) or "nothing funded"

    return f"second solver: {show(theirs)} (confidence {answer.get('confidence')}); agent: {show(mine)}"
