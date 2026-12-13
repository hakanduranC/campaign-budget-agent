"""Try the allocation engine on a fictional shop without downloading data or calling a model."""

import argparse
from datetime import date
from decimal import Decimal

from agent.compiler.spec import EMPTY_SPEC
from agent.engine.plan import decide
from agent.model import Ad, Delivery, EvidencePack, OutcomeReport, Request, Scope, SecondaryReport
from agent.rules import load_rulebook
from runtime import paths


def shop(limit_pct: int) -> EvidencePack:
    today = date(2026, 1, 15)
    request = Request(
        case_id="demo_1", campaign_id="shop", as_of=today, decision_deadline=today,
        question="Minimize cost per kept order within the return limit.", budget_usd=Decimal(120),
        objective="cost_per_outcome", success_event="kept_order", outcome_value_usd=None,
        incentive_cost_usd=None, secondary_metric="return_rate", secondary_operator="<=",
        secondary_limit_pct=Decimal(limit_pct),
    )
    ads, scopes, deliveries, orders, returns = [], [], [], [], []
    # Each placement produced 25 orders. The final column caps the next purchase.
    for i, (channel, spend, returned, cap) in enumerate(
        [("Feed", 66, 3, 120), ("Stories", 92, 2, 75), ("Search", 120, 1, 30)], start=1
    ):
        ad_id, scope_id, delivery_id = f"ad_{i}", f"scope_{i}", f"delivery_{i}"
        ads.append(Ad(ad_id=ad_id, campaign_id=request.campaign_id, ad_source="campaign"))
        scopes.append(Scope(scope_id=scope_id, channel=channel, case_id=request.case_id,
                            eligible=True, max_spend_usd=Decimal(cap)))
        deliveries.append(Delivery(delivery_id=delivery_id, scope_id=scope_id, ad_id=ad_id,
                                   delivery_date=today, spend_usd=Decimal(spend), retrieved_by="case_scope"))
        orders.append(OutcomeReport(report_id=f"orders_{i}", delivery_id=delivery_id, reported_on=today,
                                    stage="outcome", event=request.success_event, count=25 - returned, visible=True))
        returns.append(SecondaryReport(report_id=f"returns_{i}", delivery_id=delivery_id, reported_on=today,
                                       metric=request.secondary_metric, numerator=returned, denominator=25, visible=True))
    return EvidencePack(request=request, brief_path=None, ads=ads, scopes=scopes, deliveries=deliveries,
                        outcome_reports=orders, secondary_reports=returns, ad_limits=[], ab_rows=[], video_segments=[])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-returns", type=int, default=8, help="maximum return rate in percent (0 to 100)")
    args = parser.parse_args()
    if not 0 <= args.max_returns <= 100:
        parser.error("--max-returns must be between 0 and 100")
    pack = shop(args.max_returns)
    plan = decide(pack, EMPTY_SPEC, load_rulebook(paths.RULEBOOK_PATH))
    scopes = {scope.scope_id: scope for scope in pack.scopes}
    spend = {a["scope"]["scope_id"]: a["allocation_usd"] for a in plan.allocations}
    print(f"Budget ${pack.request.budget_usd}   |   Maximum returns {args.max_returns}%")
    print("Placement   Cost/kept order    Returns      Cap    Allocate")
    for option in plan.options:
        scope = scopes[option.scope_id]
        print(f"{scope.channel:<12}       ${option.primary_value:4.2f}      {option.secondary_value:5.1f}%"
              f"     ${scope.max_spend_usd:>3}        ${spend.get(scope.scope_id, 0):>3}"
              f"{'   over return limit' if not option.meets_limit else ''}")
    print(f"Unallocated ${plan.unallocated}")


if __name__ == "__main__":
    main()
