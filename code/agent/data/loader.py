"""Builds one EvidencePack per request (pipeline stage A1).

Three retrieval paths, because one is not enough:
  1. case scopes        scopes owned by the case, their deliveries and reports
  2. named ids          deliveries the question names explicitly (often outside the case scopes)
  3. campaign peers     peer ads attached to the same campaign (their scopes carry no case id)

Two time rules are applied here, before any other stage can see the data:
  * visibility: a record counts only if reported_on <= as_of (the cutoff day is included);
  * limit versions: for each (scope, ad) the row in effect at as_of is marked "current";
    older rows are "superseded", rows known but not yet effective are "future_known" (R2).
Later stages bind text conditions only from the current row, so a superseded or future
version can never add a contradicting condition.
"""

import re
from datetime import date
from decimal import Decimal
from pathlib import Path

from agent.data.repository import Repository, read_requests
from agent.model import (
    ABRow,
    Ad,
    AdLimit,
    Delivery,
    EvidencePack,
    OutcomeReport,
    Request,
    Scope,
    SecondaryReport,
    VideoSegment,
)

NAMED_DELIVERY = re.compile(r"\bdelivery_\d+\b")


def _blank_to_none(value: str | None) -> str | None:
    return value if value not in ("", None) else None


def parse_request(row: dict) -> Request:
    cleaned = {k: _blank_to_none(v) for k, v in row.items()}
    return Request(**cleaned)


def load_requests(path: Path) -> list[Request]:
    return [parse_request(row) for row in read_requests(path)]


def limit_sort_key(row: dict) -> tuple[str, str, int]:
    """Later effective date wins; ties fall back to the later report, then the higher row number."""
    return (row["effective_on"], row["reported_on"], int(row["limit_id"].rsplit("_", 1)[1]))


def resolve_limit_states(rows: list[dict], as_of: date) -> dict[str, str]:
    """Return limit_id -> state for all versions of one (scope, ad) limit."""
    cutoff = as_of.isoformat()
    states: dict[str, str] = {}
    in_effect = []
    for row in rows:
        if row["reported_on"] > cutoff:
            states[row["limit_id"]] = "not_yet_reported"
        elif row["effective_on"] > cutoff:
            states[row["limit_id"]] = "future_known"
        else:
            in_effect.append(row)
    if in_effect:
        current = max(in_effect, key=limit_sort_key)
        for row in in_effect:
            states[row["limit_id"]] = "current" if row is current else "superseded"
    return states


def build_pack(repo: Repository, request: Request) -> EvidencePack:
    cutoff = request.as_of.isoformat()

    def visible(row: dict) -> bool:
        return row["reported_on"] <= cutoff

    def sealed(row: dict, hidden: tuple[str, ...]) -> dict:
        """A record reported after as_of keeps its id and dates only: its values cannot leak."""
        return row if visible(row) else {**row, **{name: None for name in hidden}}

    delivery_rows: dict[str, tuple[dict, str]] = {}

    case_scope_rows = repo.scopes_by_case.get(request.case_id, [])
    for scope in case_scope_rows:
        for d in repo.deliveries_by_scope.get(scope["scope_id"], []):
            delivery_rows.setdefault(d["delivery_id"], (d, "case_scope"))
    for delivery_id in NAMED_DELIVERY.findall(request.question):
        if delivery_id in repo.deliveries:
            delivery_rows.setdefault(delivery_id, (repo.deliveries[delivery_id], "named_id"))
    for ad in repo.ads_by_campaign.get(request.campaign_id, []):
        if ad["ad_source"] == "peer":
            for d in repo.deliveries_by_ad.get(ad["ad_id"], []):
                delivery_rows.setdefault(d["delivery_id"], (d, "peer_campaign"))

    deliveries = [Delivery(**row, retrieved_by=how) for row, how in delivery_rows.values()
                  if row["delivery_date"] <= cutoff]  # a delivery after the cutoff is not evidence yet
    scope_ids = {s["scope_id"] for s in case_scope_rows} | {d.scope_id for d in deliveries}
    ad_ids = {d.ad_id for d in deliveries}

    limits: list[AdLimit] = []
    by_pair: dict[tuple[str, str], list[dict]] = {}
    for scope in case_scope_rows:
        for row in repo.limits_by_scope.get(scope["scope_id"], []):
            by_pair.setdefault((row["scope_id"], row["ad_id"]), []).append(row)
    for rows in by_pair.values():
        states = resolve_limit_states(rows, request.as_of)
        limits.extend(AdLimit(**sealed(row, ("max_spend_usd", "remaining_capacity", "reason")),
                              state=states[row["limit_id"]]) for row in rows)
        ad_ids.update(row["ad_id"] for row in rows)

    brief = repo.brief_path(request.campaign_id)
    return EvidencePack(
        request=request,
        brief_path=str(brief.relative_to(repo.dataset_dir.parent)) if brief else None,
        scopes=[Scope(**repo.scopes[s]) for s in sorted(scope_ids, key=_id_number)],
        ads=[Ad(**repo.ads[a]) for a in sorted(ad_ids, key=_id_number)],
        deliveries=sorted(deliveries, key=lambda d: _id_number(d.delivery_id)),
        outcome_reports=[OutcomeReport(**sealed(r, ("count", "measurement_definition")), visible=visible(r))
                         for d in deliveries
                         for r in repo.outcomes_by_delivery.get(d.delivery_id, [])],
        secondary_reports=[SecondaryReport(**sealed(r, ("numerator", "denominator")), visible=visible(r))
                           for d in deliveries
                           for r in repo.secondary_by_delivery.get(d.delivery_id, [])],
        ad_limits=sorted(limits, key=lambda lim: _id_number(lim.limit_id)),
        ab_rows=[ABRow(**sealed(r, ("assignment_method", "changed_element", "held_fixed")), visible=visible(r))
                 for d in deliveries
                 for r in repo.ab_by_delivery.get(d.delivery_id, [])],
        video_segments=[VideoSegment(**r) for d in deliveries
                        for r in repo.segments_by_delivery.get(d.delivery_id, []) if visible(r)],
    )


def _id_number(identifier: str) -> int:
    """Ids are not zero-padded (scope_29, scope_110), so sort by their number, not as text."""
    return int(identifier.rsplit("_", 1)[1])


def money(value: Decimal) -> int | float:
    """Whole dollars are written as integers, like the worked samples."""
    return int(value) if value == value.to_integral_value() else float(value)
