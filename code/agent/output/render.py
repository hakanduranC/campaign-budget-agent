"""Turns the engine's decision into the published CSV row."""

from decimal import Decimal

from agent.data.loader import money
from agent.engine.plan import Decision, Option
from agent.model import EvidencePack

PRIMARY_UNITS = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}


def metric_row(opt: Option, pack: EvidencePack) -> dict:
    req = pack.request
    secondary = {"name": req.secondary_metric, "unit": "percent", "value": opt.secondary_value,
                 "status": opt.secondary_status, "limit": float(req.secondary_limit_pct),
                 "operator": req.secondary_operator, "meets_limit": opt.meets_limit}
    if opt.bounds:
        secondary.update(opt.bounds)
    row = {
        "ad_variant_id": opt.ad_id,
        "scope": {"scope_id": opt.scope_id},
        "spend_usd": float(opt.spend),
        "qualifying_outcomes": opt.outcomes,
        "primary": {"name": req.objective, "unit": PRIMARY_UNITS.get(req.objective, "USD"),
                    "value": opt.primary_value, "status": opt.primary_status},
        "secondary": secondary,
    }
    if opt.extra_checks:
        row["additional_checks"] = opt.extra_checks
    if len(opt.delivery_ids) > 1:
        row["pooled_deliveries"] = opt.delivery_ids
        row["pooling_basis"] = opt.pooling
    return row


def evidence_refs(pack: EvidencePack, decision: Decision) -> list[dict]:
    req = pack.request
    refs = [{"source_id": req.case_id,
             "detail": f"${money(req.budget_usd)} budget; {req.secondary_metric} {req.secondary_operator} "
                       f"{money(req.secondary_limit_pct)}%"}]
    for opt in decision.options:
        for report in opt.outcome_reports:
            count = "pending" if report.count is None else f"{report.count} qualifying outcomes"
            refs.append({"source_id": report.report_id, "detail": f"{opt.ad_id} in {opt.scope_id}: {count}"})
        for sec in opt.secondary_reports:
            value = "pending" if sec.numerator is None else f"{sec.numerator} of {sec.denominator}"
            refs.append({"source_id": sec.report_id, "detail": f"{opt.ad_id} in {opt.scope_id}: {value}"})
        for check in opt.extra_checks:
            for source in check["sources"]:
                refs.append({"source_id": source, "detail": f"{opt.ad_id}: {check['metric']} {check.get('value', 'unavailable')}"})
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in decision.allocations}
    for lim in pack.ad_limits:
        if lim.state == "current" and (lim.ad_id, lim.scope_id) in funded and lim.max_spend_usd is not None:
            refs.append({"source_id": lim.limit_id,
                         "detail": f"{lim.ad_id} in {lim.scope_id} is capped at ${money(lim.max_spend_usd)}"})
    for scope in pack.scopes:
        if scope.max_spend_usd is not None and any(s == scope.scope_id for _, s in funded):
            refs.append({"source_id": scope.scope_id,
                         "detail": f"scope allocation limit is ${money(scope.max_spend_usd)}"})
    return refs


def rationale(pack: EvidencePack, decision: Decision) -> str:
    req = pack.request
    left: Decimal = decision.unallocated
    if not decision.allocations:
        reasons = sorted({b for o in decision.options for b in o.blockers}) or ["no eligible option"]
        text = (f"No spend is supported at the {req.as_of.isoformat()} cutoff "
                f"({', '.join(r.replace('_', ' ') for r in reasons)}). ${money(left)} stays unallocated.")
    else:
        parts = [f"{a['ad_variant_id']} in {a['scope']['scope_id']} gets ${a['allocation_usd']}" for a in decision.allocations]
        text = "Fund " + "; ".join(parts) + f": confirmed results by the cutoff and within the {req.secondary_metric} limit."
        if left > 0:
            text += f" ${money(left)} stays unallocated because caps or limits leave no further supported room."
    if decision.notes:
        text += " What would change the plan: " + "; ".join(decision.notes[:2]) + "."
    return text


def output_row(pack: EvidencePack, decision: Decision) -> dict:
    return {
        "case_id": pack.request.case_id,
        "allocations_json": decision.allocations,
        "unallocated_budget_usd": money(decision.unallocated),
        "decision_metrics_json": [metric_row(o, pack) for o in decision.options],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": evidence_refs(pack, decision),
        "rationale": rationale(pack, decision),
    }
