"""Claim checks and the two ledgers: unsupported spending (US) and unnecessary abstention (UA).

For every case the evaluator compares the agent's row with its own recomputation:
  * reported metrics against the raw reports (value, status, meets_limit);
  * every funded placement against the structured evidence (US ledger);
  * money the agent left unallocated although the structured plan would spend it (UA ledger).
A difference is accepted only when the agent's trace names the text fact or creative check that
causes it; that fact was quoted from a record and checked by code. An unexplained difference is
REVIEW: a person should look at it. The evaluator never imports agent code; the trace is data.
"""

import json
from fractions import Fraction
from pathlib import Path

from evaluator.invariants import Verdict, current_limit
from evaluator.raw import RawData
from evaluator.recompute import Line, half_even_2, lines_for, structured_plan

# Typed text facts that can lawfully move money away from, or towards, the structured plan.
MONEY_FACTS = ("shared_caps", "bookings", "plan_options", "booking_rules", "metric_requirements", "min_outcomes",
               "pending_policies", "bounded_pending", "ad_values", "report_roles", "pooling")


def load_trace(trace_dir: Path | None, case_id: str) -> dict | None:
    path = trace_dir / f"{case_id}.json" if trace_dir else None
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _declared(trace: dict | None) -> tuple[set[str], dict[tuple[str, str], list[str]], bool]:
    """(text fact types in the trace, blockers per (scope, ad), agent marked the case REVIEW)."""
    if trace is None:
        return set(), {}, False
    steps = {s["step"]: s for s in trace.get("steps", [])}
    facts = {k for k in steps.get("text_compiler", {}).get("items", {}) if k in MONEY_FACTS}
    blockers = {(o["scope_id"], o["ad_id"]): o.get("blockers", []) for o in steps.get("options", {}).get("items", [])}
    return facts, blockers, trace.get("status") == "REVIEW"


def check_claims(request: dict, row: dict, parsed: dict, raw: RawData, trace: dict | None, v: Verdict) -> dict:
    """Adds findings to the verdict and returns the ledger amounts for the summary."""
    lines = {(line.scope_id, line.ad_id): line for line in lines_for(raw, request)}
    facts, blockers, agent_review = _declared(trace)
    ledger = {"us_usd": Fraction(0), "ua_usd": Fraction(0), "explained_by_text": False}
    if agent_review:
        v.review.append("the agent marked this case REVIEW: " + "; ".join(trace.get("review_reasons", [])))

    # 1. reported metrics against the raw reports
    roles_declared = "report_roles" in facts or "pooling" in facts or "bounded_pending" in facts
    for item in parsed["decision_metrics_json"]:
        key = (item["scope"]["scope_id"], item["ad_variant_id"])
        line = lines.get(key)
        if line is None:
            v.review.append(f"metrics reported for {key[1]} in {key[0]}, which the evaluator does not see as an option")
            continue
        problems = _metric_differences(item, line)
        if problems and not roles_declared:
            v.review.append(f"{key[1]} in {key[0]}: " + "; ".join(problems))
        elif problems:
            v.notes.append(f"{key[1]} in {key[0]} differs from the latest raw report as declared by a text fact "
                           f"({', '.join(sorted(facts & {'report_roles', 'pooling', 'bounded_pending'}))})")
    v.checked.append("metrics_recomputed")

    # 2. unsupported spending: every funded placement needs support
    funded: dict[tuple[str, str], Fraction] = {}
    for a in parsed["allocations_json"]:
        key = (a["scope"]["scope_id"], a["ad_variant_id"])
        funded[key] = funded.get(key, Fraction(0)) + Fraction(str(a["allocation_usd"]))
    for key, amount in funded.items():
        line = lines.get(key)
        if line is None:
            continue  # already failed by the invariants
        if not line.supported:
            if facts & {"report_roles", "bounded_pending", "pooling", "plan_options", "bookings"}:
                v.notes.append(f"{key[1]} in {key[0]}: funded although {line.reasons[0]} by the structured columns; "
                               f"the trace names a text fact ({', '.join(sorted(facts))})")
                ledger["explained_by_text"] = True
            else:
                ledger["us_usd"] += amount
                v.review.append(f"US: ${float(amount):g} on {key[1]} in {key[0]} but {line.reasons[0]}")
    v.checked.append("unsupported_spending")

    # 3. unnecessary abstention: compare with the evaluator's structured plan
    plan = structured_plan(raw, request, list(lines.values()), current_limit)
    for key, amount in plan.items():
        got = funded.get(key, Fraction(0))
        if got >= amount:
            continue
        reasons = [b for b in blockers.get(key, []) if b not in ("secondary_limit_failed", "outcome_pending")]
        other_spend = sum(funded.values(), Fraction(0)) >= sum(plan.values(), Fraction(0))
        if reasons or facts or other_spend:
            why = (", ".join(sorted(set(reasons))) or ", ".join(sorted(facts)) or "the money went to another placement")
            v.notes.append(f"{key[1]} in {key[0]}: structured plan gives ${float(amount):g}, agent ${float(got):g} ({why})")
            ledger["explained_by_text"] = True
        else:
            ledger["ua_usd"] += amount - got
            v.review.append(f"UA: the structured plan would put ${float(amount):g} on {key[1]} in {key[0]}, "
                            f"the agent ${float(got):g}, and the trace gives no reason")
    # money on a placement the structured plan would not pick: accepted when the trace names why the
    # structured pick was set aside (a creative check or another declared blocker), or a text fact
    displaced = {k: sorted(set(blockers.get(k, []))) for k in plan if funded.get(k, Fraction(0)) < plan[k] and blockers.get(k)}
    for key, amount in funded.items():
        if key in plan or lines.get(key) is None or not lines[key].supported:
            continue
        if displaced:
            why = "; ".join(f"{k[1]} in {k[0]}: {', '.join(b)}" for k, b in displaced.items())
            v.notes.append(f"${float(amount):g} on {key[1]} in {key[0]} instead of the structured pick ({why})")
            ledger["explained_by_text"] = True
        elif not facts:
            v.review.append(f"${float(amount):g} on {key[1]} in {key[0]} is not in the structured plan and no text fact explains it")
    v.checked.append("unnecessary_abstention")
    return ledger


def _metric_differences(item: dict, line: Line) -> list[str]:
    out = []
    if "spend_usd" in item and abs(Fraction(str(item["spend_usd"])) - line.spend) > Fraction(1, 100):
        out.append(f"spend {item['spend_usd']} vs raw {float(line.spend)}")
    if "qualifying_outcomes" in item and item["qualifying_outcomes"] != line.outcomes:
        out.append(f"outcomes {item['qualifying_outcomes']} vs raw {line.outcomes}")
    secondary = item["secondary"]
    if line.secondary_state == "confirmed":
        value = half_even_2(Fraction(line.sec_num * 100, line.sec_den))
        if secondary.get("value") is None or abs(secondary["value"] - value) > 0.005:
            out.append(f"secondary {secondary.get('value')} vs raw {value}")
        if secondary.get("meets_limit") != line.meets_limit:
            out.append(f"meets_limit {secondary.get('meets_limit')} vs raw {line.meets_limit}")
    elif secondary.get("status") == "confirmed":
        out.append(f"secondary reported as confirmed but raw is {line.secondary_state}")
    primary = item["primary"]
    if primary.get("name") == "cost_per_outcome" and line.outcomes and primary.get("status") == "confirmed":
        value = half_even_2(line.spend / line.outcomes)
        if primary.get("value") is None or abs(primary["value"] - value) > 0.005:
            out.append(f"cost per outcome {primary.get('value')} vs raw {value}")
    if line.outcome_state == "pending" and primary.get("status") == "confirmed":
        out.append("primary reported as confirmed but the raw outcome is pending")
    return out
