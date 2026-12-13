"""Evidence explorer: prints everything the agent retrieves for one case, in readable form.

    uv run --project code python code/explore.py case_126
    uv run --project code python code/explore.py case_01 --sample
"""

import argparse

from agent.compiler.spec import EMPTY_SPEC
from agent.data.loader import build_pack, load_requests
from agent.data.repository import Repository
from agent.engine.plan import build_options
from runtime import paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the evidence pack of one case")
    parser.add_argument("case_id")
    parser.add_argument("--sample", action="store_true", help="look in sample_marketing_requests.csv")
    args = parser.parse_args()
    name = "sample_marketing_requests.csv" if args.sample else "marketing_requests.csv"
    request = next((r for r in load_requests(paths.DATASET_DIR / name) if r.case_id == args.case_id), None)
    if request is None:
        raise SystemExit(f"{args.case_id} not found in {name}")
    pack = build_pack(Repository(paths.DATASET_DIR), request)

    print(f"{request.case_id} ({request.campaign_id})  as_of {request.as_of}  deadline {request.decision_deadline}")
    print(f"budget {request.budget_usd} USD  objective {request.objective}  "
          f"limit {request.secondary_metric} {request.secondary_operator} {request.secondary_limit_pct}%")
    print(f"brief: {pack.brief_path}\nquestion: {request.question}\n")
    print("SCOPES")
    for s in pack.scopes:
        owner = "case" if s.case_id == request.case_id else ("peer" if s.case_id is None else s.case_id)
        print(f"  {s.scope_id:<11} {owner:<5} eligible={s.eligible!s:<5} cap={s.max_spend_usd}  {s.region} / {s.platform}")
    print("DELIVERIES")
    for d in pack.deliveries:
        print(f"  {d.delivery_id:<14} {d.scope_id:<11} {d.ad_id:<7} spend={d.spend_usd}  via {d.retrieved_by}")
    print("OUTCOME REPORTS   (* = after the cutoff, not usable)")
    for r in sorted(pack.outcome_reports, key=lambda r: (r.delivery_id, r.reported_on)):
        print(f"  {'' if r.visible else '*'}{r.report_id:<20} {r.delivery_id:<14} {r.stage:<8} {r.event}  "
              f"count={r.count}  {r.reported_on}")
    print("SECONDARY REPORTS")
    for r in sorted(pack.secondary_reports, key=lambda r: (r.delivery_id, r.reported_on)):
        print(f"  {'' if r.visible else '*'}{r.report_id:<22} {r.delivery_id:<14} {r.metric}  "
              f"{r.numerator}/{r.denominator}  {r.reported_on}")
    print("AD LIMITS   (state decides which version applies)")
    for lim in pack.ad_limits:
        print(f"  {lim.limit_id:<14} {lim.scope_id:<11} {lim.ad_id:<7} max={lim.max_spend_usd}  "
              f"reported {lim.reported_on} effective {lim.effective_on}  [{lim.state}]")
    print("OPTIONS (structured columns only, no text constraints)")
    for o in build_options(pack, EMPTY_SPEC):
        print(f"  {o.ad_id} in {o.scope_id}: primary={o.primary_value} ({o.primary_status})  "
              f"secondary={o.secondary_value} ({o.secondary_status})  "
              f"{'FUNDABLE' if o.fundable else 'blocked: ' + ', '.join(o.blockers)}")


if __name__ == "__main__":
    main()
