"""Invariants: rules that must hold for every plan, whatever the strategy. Breaking one is a FAIL.

Budget reconciliation, eligible scope, campaign ad with a delivery in the scope, the ad limit in
effect (R2, R3), the scope cap (R1: an empty cap is no cap), citations that exist and were
visible at the cutoff. Plan quality is judged in ledgers.py.
"""

import json
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction

from contracts.output import JSON_COLUMNS
from evaluator.raw import RawData


@dataclass
class Verdict:
    case_id: str
    failed: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)

    review: list[str] = field(default_factory=list)
    parsed: dict | None = None  # the JSON cells, once they are known to be well formed

    @property
    def verdict(self) -> str:
        return "FAIL" if self.failed else "REVIEW" if self.review else "PASS"


def current_limit(raw: RawData, scope_id: str, ad_id: str, as_of: str) -> Decimal | None:
    """Independent re-derivation of the limit in effect (R2, R3): reported and effective by as_of."""
    rows = [r for r in raw.limits if r["scope_id"] == scope_id and r["ad_id"] == ad_id
            and r["reported_on"] <= as_of and r["effective_on"] <= as_of]
    if not rows:
        return None
    best = max(rows, key=lambda r: (r["effective_on"], r["reported_on"], int(r["limit_id"].rsplit("_", 1)[1])))
    return None if best["max_spend_usd"] is None else Decimal(str(best["max_spend_usd"]))


def check_case(request: dict, row: dict | None, raw: RawData) -> Verdict:
    v = Verdict(request["case_id"])
    if row is None:
        v.failed.append("no output row for this case")
        return v
    parsed = {}
    for col in JSON_COLUMNS:
        try:
            parsed[col] = json.loads(row[col])
            if not isinstance(parsed[col], list) or not all(isinstance(x, dict) for x in parsed[col]):
                v.failed.append(f"{col} is not an array of objects")
        except json.JSONDecodeError:
            v.failed.append(f"{col} is not valid JSON")
    if v.failed:
        return v
    v.checked.append("json_shape")

    as_of = request["as_of"]
    budget = Fraction(request["budget_usd"])
    allocations = parsed["allocations_json"]
    try:
        placements: dict[tuple[str, str], Fraction] = {}
        for a in allocations:  # the same placement split over several rows still counts once
            key = (a["scope"]["scope_id"], a["ad_variant_id"])
            placements[key] = placements.get(key, Fraction(0)) + Fraction(str(a["allocation_usd"]))
        unallocated = Fraction(str(row["unallocated_budget_usd"]))
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        v.failed.append(f"allocation fields are malformed: {type(exc).__name__}")
        return v
    spent = sum(placements.values(), Fraction(0))
    if unallocated < 0:
        v.failed.append(f"unallocated budget is negative ({unallocated})")
    if spent + unallocated != budget:
        v.failed.append(f"budget does not reconcile: {spent} + {unallocated} != {budget}")
    v.checked.append("budget_reconciles")

    per_scope: dict[str, Fraction] = {}
    for (scope_id, ad_id), amount in placements.items():
        scope = raw.scopes.get(scope_id)
        if scope is None or scope["case_id"] != request["case_id"]:
            v.failed.append(f"{scope_id} does not belong to this case")
            continue
        if scope["eligible"] != 1:
            v.failed.append(f"{scope_id} is not eligible")
        ad = raw.ads.get(ad_id)
        if ad is None or ad["ad_source"] != "campaign" or ad["campaign_id"] != request["campaign_id"]:
            v.failed.append(f"{ad_id} is not an ad of this campaign")
        if ad_id not in raw.ads_in_scope.get(scope_id, set()):
            v.failed.append(f"{ad_id} has no delivery in {scope_id}")
        if amount <= 0:
            v.failed.append(f"non-positive allocation for {ad_id} in {scope_id}")
        limit = current_limit(raw, scope_id, ad_id, as_of)
        if limit is not None and amount > Fraction(limit):
            v.failed.append(f"{ad_id} in {scope_id}: {amount} USD exceeds the limit in effect ({limit} USD)")
        per_scope[scope_id] = per_scope.get(scope_id, Fraction(0)) + amount
    for scope_id, total in per_scope.items():
        cap = raw.scopes[scope_id]["max_spend_usd"]
        if cap is not None and total > Fraction(str(cap)):
            v.failed.append(f"{scope_id}: {total} USD exceeds the scope cap ({cap} USD)")
    v.checked.extend(["eligible_scope", "campaign_ad", "limit_in_effect", "scope_cap"])

    for ref in parsed["evidence_refs_json"]:
        source = ref.get("source_id")
        if source == request["case_id"]:
            continue
        if source not in raw.known_ids:
            v.failed.append(f"cited source {source} does not exist")
        elif raw.report_dates.get(source, "") > as_of:
            v.failed.append(f"cited source {source} was reported after the cutoff")
    v.checked.append("citations_exist_and_visible")
    v.parsed = parsed
    return v
