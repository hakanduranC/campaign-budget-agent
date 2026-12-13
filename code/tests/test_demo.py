"""Exercise the public demo without any challenge data or model calls."""

from decimal import Decimal

import pytest

from agent.compiler.spec import EMPTY_SPEC
from agent.engine.plan import decide
from demo import shop


@pytest.mark.parametrize(("rate", "allocation", "left"), [
    (8, {"scope_2": 75, "scope_3": 30}, 15),
    (12, {"scope_1": 120}, 0),
    (0, {}, 120),
])
def test_return_limit_and_caps(rate, allocation, left, rules):
    pack = shop(rate)
    plan = decide(pack, EMPTY_SPEC, rules)
    actual = {a["scope"]["scope_id"]: a["allocation_usd"] for a in plan.allocations}
    assert actual == allocation
    assert plan.unallocated == Decimal(left)
    assert sum(actual.values()) + plan.unallocated == pack.request.budget_usd
