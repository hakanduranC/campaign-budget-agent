"""The evaluator's own numbers and its own structured plan, rebuilt from the raw tables.

Nothing here comes from the agent's code. The evaluator recomputes, for every (ad, eligible
scope) of a case, the spend, qualifying outcomes and secondary rate from the latest reports
visible at as_of, then builds the plan a careful analyst would make from the structured columns
alone. Differences from the agent's row are not automatically errors: free text can add rules.
They are classified by the checks in ledgers.py.
"""

from dataclasses import dataclass, field
from fractions import Fraction

from evaluator.raw import RawData

# Measurement definitions that say "this is not the measured qualifying count" (the evaluator's own reading).
NOT_MEASURED_WORDS = ("placeholder", "dashboard", "planning deck", "planning attribution", "provisional")


def half_even_2(value: Fraction) -> float:
    return round(value * 100) / 100


@dataclass
class Line:
    scope_id: str
    ad_id: str
    deliveries: list[str]
    spend: Fraction
    outcomes: int | None = None  # None: missing or pending
    outcome_state: str = "missing"  # confirmed | pending | missing
    sec_num: int | None = None
    sec_den: int | None = None
    secondary_state: str = "missing"
    meets_limit: bool | None = None
    reasons: list[str] = field(default_factory=list)  # why the structured columns do not support spend

    @property
    def supported(self) -> bool:
        return not self.reasons


def _passes(num: int, den: int, operator: str, limit: Fraction) -> bool:
    lhs, rhs = num * 100, limit * den
    return lhs <= rhs if operator == "<=" else lhs >= rhs if operator == ">=" else lhs == rhs


def lines_for(raw: RawData, request: dict) -> list[Line]:
    as_of = request["as_of"]
    limit = Fraction(request["secondary_limit_pct"])
    eligible = {s for s, row in raw.scopes.items() if row["case_id"] == request["case_id"] and row["eligible"] == 1}
    grouped: dict[tuple[str, str], list] = {}
    for d in raw.deliveries:
        ad = raw.ads.get(d["ad_id"])
        if (d["scope_id"] in eligible and d["delivery_date"] <= as_of and ad is not None
                and ad["ad_source"] == "campaign" and ad["campaign_id"] == request["campaign_id"]):
            grouped.setdefault((d["scope_id"], d["ad_id"]), []).append(d)
    lines = []
    for (scope_id, ad_id), deliveries in sorted(grouped.items()):
        line = Line(scope_id, ad_id, [d["delivery_id"] for d in deliveries],
                    sum((Fraction(str(d["spend_usd"])) for d in deliveries), Fraction(0)))
        outcomes = [_measured_outcome(raw, d["delivery_id"], request["success_event"], as_of) for d in deliveries]
        secondaries = [raw.latest_secondary(d["delivery_id"], request["secondary_metric"], as_of) for d in deliveries]
        if any(o is None for o in outcomes):
            line.reasons.append("no qualifying outcome report by the cutoff")
        elif any(o["count"] is None for o in outcomes):
            line.outcome_state = "pending"
            line.reasons.append("the outcome is pending at the cutoff")
        else:
            line.outcome_state, line.outcomes = "confirmed", sum(o["count"] for o in outcomes)
            if line.outcomes == 0:
                line.reasons.append("zero confirmed outcomes")
        if any(s is None for s in secondaries):
            line.reasons.append("no secondary report by the cutoff")
        elif any(s["numerator"] is None for s in secondaries):
            line.secondary_state = "pending"
            line.reasons.append("the secondary result is pending at the cutoff")
        else:
            line.sec_num = sum(s["numerator"] for s in secondaries)
            line.sec_den = sum(s["denominator"] or 0 for s in secondaries)
            if line.sec_den:
                line.secondary_state = "confirmed"
                line.meets_limit = _passes(line.sec_num, line.sec_den, request["secondary_operator"], limit)
                if not line.meets_limit:
                    line.reasons.append(f"the secondary limit fails ({line.sec_num}/{line.sec_den})")
            else:
                line.reasons.append("the secondary denominator is zero")
        lines.append(line)
    return lines


def _measured_outcome(raw: RawData, delivery_id: str, event: str, as_of: str):
    rows = [r for r in raw.outcomes if r["delivery_id"] == delivery_id and r["event"] == event and r["reported_on"] <= as_of]
    measured = [r for r in rows if not any(w in (r["measurement_definition"] or "").lower() for w in NOT_MEASURED_WORDS)]
    return (measured or rows)[-1] if rows else None


def rank(line: Line, request: dict) -> Fraction | None:
    """Higher is better. None: the objective gives no positive reason to fund the line."""
    if not line.supported or not line.outcomes or not line.spend:
        return None
    objective = request["objective"]
    if objective == "net_value":
        if not request.get("outcome_value_usd"):
            return None
        unit = Fraction(request["outcome_value_usd"]) - Fraction(request.get("incentive_cost_usd") or 0)
        net = line.outcomes * unit - line.spend
        return net / line.spend if net > 0 else None
    return Fraction(line.outcomes) / line.spend  # cost per outcome and outcomes per dollar rank the same way


def structured_plan(raw: RawData, request: dict, lines: list[Line], limit_of) -> dict[tuple[str, str], Fraction]:
    """Greedy fill by rank under the budget, scope caps and the ad limits in effect."""
    budget = Fraction(request["budget_usd"])
    room = {s: (None if row["max_spend_usd"] is None else Fraction(str(row["max_spend_usd"])))
            for s, row in raw.scopes.items() if row["case_id"] == request["case_id"]}
    plan: dict[tuple[str, str], Fraction] = {}
    ranked = sorted(((rank(line, request), line) for line in lines if rank(line, request) is not None),
                    key=lambda pair: (-pair[0], int(pair[1].scope_id.rsplit("_", 1)[1]), int(pair[1].ad_id.rsplit("_", 1)[1])))
    for _, line in ranked:
        amount = budget
        if room.get(line.scope_id) is not None:
            amount = min(amount, room[line.scope_id])
        limit = limit_of(raw, line.scope_id, line.ad_id, request["as_of"])
        if limit is not None:
            amount = min(amount, Fraction(limit))
        if amount <= 0:
            continue
        plan[(line.scope_id, line.ad_id)] = amount
        budget -= amount
        if room.get(line.scope_id) is not None:
            room[line.scope_id] -= amount
    return plan
