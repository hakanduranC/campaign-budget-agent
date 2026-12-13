"""Deterministic plan engine: every number, status and dollar is decided here, never by a model.

Inputs: the evidence pack (records visible at as_of, limit versions resolved) and the checked
CaseSpec (typed facts the compiler read from free text). With an empty CaseSpec the engine uses
structured columns only; that mode reproduces the 37 worked samples.

Order of work for one case:
  1. options     one candidate per (ad, eligible scope); snapshots resolved; arms pooled or not
  2. gates       outcome confirmed, secondary limit (exact integers), extra required metrics,
                 minimum outcomes, worst-case bounds for a pending audit
  3. allocation  fixed bookings (choose blocks) or divisible budget (rank and fill), under the
                 budget, scope caps, ad limits in effect and shared caps
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from math import ceil, floor

from agent.compiler.spec import CaseSpec
from agent.data.loader import _id_number, money
from agent.model import EvidencePack, OutcomeReport, SecondaryReport
from agent.rules import Rulebook

NOT_A_MEASURED_OUTCOME = {"operational_dashboard", "placeholder", "planning_claim"}


def cents(value: Fraction) -> float:
    """Two decimals, round-half-even (R6). round() on a Fraction is exact banker's rounding."""
    return round(value * 100) / 100


@dataclass
class Option:
    """One candidate: an ad in an eligible scope, with the evidence behind it."""

    ad_id: str
    scope_id: str
    delivery_ids: list[str]
    spend: Decimal
    outcome_reports: list[OutcomeReport] = field(default_factory=list)
    secondary_reports: list[SecondaryReport] = field(default_factory=list)
    outcomes: int | None = None
    sec_num: int | None = None
    sec_den: int | None = None
    primary_status: str = "unavailable"
    primary_value: float | int | None = None
    secondary_status: str = "unavailable"
    secondary_value: float | None = None
    meets_limit: bool | None = None
    bounds: dict | None = None  # best/worst case of a pending audit, when the text gives the counts
    extra_checks: list[dict] = field(default_factory=list)
    pooling: str | None = None  # how several deliveries of one arm were combined
    arm_note: str | None = None  # why the arm's result cannot be used as one number
    unit_value: Fraction | None = None  # value per outcome after incentive (net_value objective)
    rank: Fraction | None = None  # higher is better
    blockers: list[str] = field(default_factory=list)

    @property
    def fundable(self) -> bool:
        return not self.blockers


@dataclass
class Decision:
    options: list[Option]
    allocations: list[dict]
    unallocated: Decimal
    rules_fired: list[str]
    notes: list[str]  # facts the writer must mention (why money was left, what would change the plan)
    test_plan: dict | None = None  # R7 numbers for a proposed test (cost, balance, fits or not)


def _latest(reports: list):
    return max(reports, key=lambda r: (r.reported_on, _id_number(r.report_id)), default=None)


def _resolve_outcome(pack: EvidencePack, delivery_id: str, roles: dict[str, str]) -> OutcomeReport | None:
    """Snapshot rule: visible, qualifying event, a measured count (not a dashboard or deck), then latest."""
    req = pack.request
    measured = [r for r in pack.outcome_reports
                if r.delivery_id == delivery_id and r.visible and r.stage == "outcome"
                and r.event == req.success_event and roles.get(r.report_id) not in NOT_A_MEASURED_OUTCOME]
    controlling = [r for r in measured if roles.get(r.report_id) == "authoritative"]
    return _latest(controlling or measured)  # a count the text names as controlling wins over a later one


def _resolve_secondary(pack: EvidencePack, delivery_id: str, metric: str) -> SecondaryReport | None:
    return _latest([r for r in pack.secondary_reports
                    if r.delivery_id == delivery_id and r.visible and r.metric == metric])


def build_options(pack: EvidencePack, spec: CaseSpec) -> list[Option]:
    req = pack.request
    ads = {a.ad_id: a for a in pack.ads}
    roles = {r.report_id: r.role for r in spec.report_roles}
    arm_of = {r.delivery_id: (r.comparison_id, r.arm_id) for r in pack.ab_rows if r.visible}
    pooling_of = {(p.comparison_id, p.arm_id): p.pooling for p in spec.pooling}
    eligible = {s.scope_id for s in pack.scopes if s.case_id == req.case_id and s.eligible}
    grouped: dict[tuple[str, str], list] = {}
    for d in pack.deliveries:
        ad = ads[d.ad_id]
        if d.scope_id in eligible and ad.ad_source == "campaign" and ad.campaign_id == req.campaign_id:
            grouped.setdefault((d.scope_id, d.ad_id), []).append(d)

    arm_deliveries: dict[tuple[str, str], set[str]] = {}
    for row in pack.ab_rows:  # an arm is judged as a whole, wherever its deliveries ran
        if row.visible:
            arm_deliveries.setdefault((row.comparison_id, row.arm_id), set()).add(row.delivery_id)

    options: list[Option] = []
    for (scope_id, ad_id), deliveries in sorted(grouped.items(),
                                                key=lambda kv: (_id_number(kv[0][0]), _id_number(kv[0][1]))):
        opt = Option(ad_id, scope_id, [d.delivery_id for d in deliveries],
                     sum((d.spend_usd for d in deliveries), Decimal(0)))
        arms = {arm_of[d.delivery_id] for d in deliveries if d.delivery_id in arm_of}
        split_arm = next((arm for arm in sorted(arms) if len(arm_deliveries.get(arm, ())) > 1), None)
        if len(deliveries) > 1 or split_arm:
            verdict = pooling_of.get(split_arm or arm_of.get(deliveries[0].delivery_id), "no_contradiction")
            opt.pooling = verdict
            outside = split_arm is not None and not arm_deliveries[split_arm] <= set(opt.delivery_ids)
            if verdict == "invalid_overlap_or_outside_roster":
                # Candidate P16: the arm has no usable metric; one delivery never stands in for the arm.
                opt.blockers.append("arm_cannot_be_pooled")
                opt.arm_note = ("this arm has several deliveries that cannot be pooled"
                                + (" (one of them ran outside this placement)" if outside else ""))
        outcomes = [_resolve_outcome(pack, d.delivery_id, roles) for d in deliveries]
        secondaries = [_resolve_secondary(pack, d.delivery_id, req.secondary_metric) for d in deliveries]
        opt.outcome_reports = [r for r in outcomes if r]
        opt.secondary_reports = [r for r in secondaries if r]
        if all(r is not None for r in outcomes):
            opt.outcomes = None if any(r.count is None for r in outcomes) else sum(r.count for r in outcomes)
        if all(r is not None for r in secondaries):
            if not any(r.numerator is None for r in secondaries):
                opt.sec_num = sum(r.numerator for r in secondaries)  # pooled arms add counts, never rates
            opt.sec_den = sum(r.denominator or 0 for r in secondaries)
        _score_primary(opt, pack, spec)
        _score_secondary(opt, pack, spec)
        _check_extra_metrics(opt, pack, spec)
        if "arm_cannot_be_pooled" in opt.blockers:  # P16: report the arm metric as unavailable
            opt.primary_status, opt.primary_value, opt.rank = "unavailable", None, None
            opt.secondary_status, opt.secondary_value, opt.meets_limit = "unavailable", None, None
        options.append(opt)
    return options


def _unit_value(ad_id: str, pack: EvidencePack, spec: CaseSpec) -> Fraction | None:
    """Value per outcome after the per-outcome incentive: ad-specific text value first, then the request."""
    req = pack.request
    stated = next((Fraction(str(v.value_per_outcome_usd)) for v in spec.ad_values if v.ad_id == ad_id), None)
    gross = stated if stated is not None else (Fraction(req.outcome_value_usd) if req.outcome_value_usd is not None else None)
    return None if gross is None else gross - Fraction(req.incentive_cost_usd or 0)


def _score_primary(opt: Option, pack: EvidencePack, spec: CaseSpec) -> None:
    req = pack.request
    if not opt.outcome_reports or len(opt.outcome_reports) < len(opt.delivery_ids):
        opt.blockers.append("no_outcome_report_by_cutoff")
        return
    if opt.outcomes is None:
        opt.primary_status = "pending"
        opt.blockers.append("outcome_pending")
        return
    for rule in spec.min_outcomes:
        if opt.outcomes < rule.minimum_confirmed_outcomes:
            opt.blockers.append("below_minimum_confirmed_outcomes")
    spend = Fraction(opt.spend)
    if req.objective == "max_confirmed_outcomes":
        opt.primary_status, opt.primary_value = "confirmed", opt.outcomes
        opt.rank = Fraction(opt.outcomes) / spend if spend else None  # R4: per dollar when divisible
    elif req.objective == "net_value":
        opt.unit_value = _unit_value(opt.ad_id, pack, spec)
        if opt.unit_value is None:
            opt.blockers.append("value_per_outcome_not_found")
            return
        net = opt.outcomes * opt.unit_value - spend
        opt.primary_status, opt.primary_value = "confirmed", cents(net)
        opt.rank = net / spend if spend else None  # R5: net value per dollar
        if net <= 0:
            opt.blockers.append("net_value_not_positive")  # candidate P18
    else:  # cost_per_outcome
        if opt.outcomes > 0:
            cost = spend / opt.outcomes
            opt.primary_status, opt.primary_value = "confirmed", cents(cost)
            opt.rank = -cost
    if opt.outcomes == 0:
        opt.blockers.append("zero_confirmed_outcomes")  # candidate P5: a ratio on zero is unavailable


def _passes(numerator: int, denominator: int, operator: str, limit_pct: Fraction) -> bool:
    lhs, rhs = numerator * 100, limit_pct * denominator  # exact integers, no rounding (R6)
    return lhs <= rhs if operator == "<=" else lhs >= rhs if operator == ">=" else lhs == rhs


def _score_secondary(opt: Option, pack: EvidencePack, spec: CaseSpec) -> None:
    req = pack.request
    limit = Fraction(req.secondary_limit_pct)
    if len(opt.secondary_reports) < len(opt.delivery_ids):
        opt.blockers.append("no_secondary_report_by_cutoff")
        return
    if opt.sec_num is None:
        opt.secondary_status = "pending"
        bound = next((b for b in spec.bounded_pending if b.ad_id == opt.ad_id and b.scope_id == opt.scope_id), None)
        consistent = (bound is not None and bound.cohort_size > 0
                      and bound.reviewed + bound.unresolved == bound.cohort_size
                      and 0 <= bound.known_failures <= bound.reviewed
                      and (not opt.sec_den or opt.sec_den == bound.cohort_size))
        if consistent:
            low, high = bound.known_failures, bound.known_failures + bound.unresolved  # each open item adds at most one
            opt.bounds = {"best_case_pct": cents(Fraction(low * 100, bound.cohort_size)),
                          "worst_case_pct": cents(Fraction(high * 100, bound.cohort_size)),
                          "reviewed": bound.reviewed, "unresolved": bound.unresolved}
            operator = req.secondary_operator
            passes = [_passes(n, bound.cohort_size, operator, limit) for n in (low, high)]
            if all(passes):
                opt.meets_limit = True  # every possible final result is within the limit
                return
            if not any(passes):
                opt.meets_limit = False
            opt.blockers.append("worst_case_exceeds_limit")
            return
        opt.blockers.append("secondary_pending")
        return
    if not opt.sec_den:
        opt.blockers.append("secondary_unavailable")
        return
    opt.secondary_status = "confirmed"
    opt.secondary_value = cents(Fraction(opt.sec_num * 100, opt.sec_den))
    opt.meets_limit = _passes(opt.sec_num, opt.sec_den, req.secondary_operator, limit)
    if not opt.meets_limit:
        opt.blockers.append("secondary_limit_failed")


def _check_extra_metrics(opt: Option, pack: EvidencePack, spec: CaseSpec) -> None:
    """Quality conditions the question adds to the structured secondary limit (each must pass too)."""
    for rule in spec.metric_requirements:
        if not rule.db_metric or rule.applies_to != "each_funded_option" or rule.db_metric == pack.request.secondary_metric:
            continue
        if rule.limit_count is None and rule.limit_pct is None:
            continue  # the text gave no threshold that code can apply
        reports = [_resolve_secondary(pack, d, rule.db_metric) for d in opt.delivery_ids]
        check = {"metric": rule.db_metric, "operator": rule.operator, "limit_pct": rule.limit_pct,
                 "limit_count": rule.limit_count, "sources": [r.report_id for r in reports if r], "passes": None}
        if any(r is None or r.numerator is None or not r.denominator for r in reports):
            opt.blockers.append("required_metric_unavailable")
        else:
            num, den = sum(r.numerator for r in reports), sum(r.denominator for r in reports)
            check["value"] = f"{num}/{den}"
            if rule.limit_count is not None:
                passes = {"<=": num <= rule.limit_count, ">=": num >= rule.limit_count, "==": num == rule.limit_count}[rule.operator]
            else:
                passes = _passes(num, den, rule.operator, Fraction(str(rule.limit_pct)))
            check["passes"] = passes
            if not passes:
                opt.blockers.append("required_metric_failed")
        opt.extra_checks.append(check)


def decide(pack: EvidencePack, spec: CaseSpec, rules: Rulebook,
           creative_blocks: dict[tuple[str, str | None], list[str]] | None = None, test_terms=None) -> Decision:
    _require_implemented(rules)
    options = build_options(pack, spec)
    req = pack.request
    fired, notes = [], []
    blocks = creative_blocks or {}
    for opt in options:  # creative gate: a placement whose creative breaks a stated requirement cannot run
        for reason in blocks.get((opt.ad_id, opt.scope_id), []) + blocks.get((opt.ad_id, None), []):
            opt.blockers.append(reason.split(":")[0])
            notes.append(f"{opt.ad_id} in {opt.scope_id}: {reason}")
    room: dict[str, Decimal | None] = {}
    for scope in pack.scopes:
        if scope.case_id == req.case_id and scope.eligible:
            room[scope.scope_id] = scope.max_spend_usd
            if scope.max_spend_usd is None:
                fired.append("R1")
    limits = {(lim.scope_id, lim.ad_id): lim for lim in pack.ad_limits if lim.state == "current"}
    future = [lim for lim in pack.ad_limits if lim.state == "future_known"]
    if any(lim.state != "current" for lim in pack.ad_limits):
        fired.append("R2")
    for lim in future:
        notes.append(f"{lim.limit_id}: limit of ${money(lim.max_spend_usd or Decimal(0))} for {lim.ad_id} in "
                     f"{lim.scope_id} takes effect on {lim.effective_on}, after this decision")
    for opt in options:  # eligible is not the same as fundable: no room means no spend
        limit = limits.get((opt.scope_id, opt.ad_id))
        if room.get(opt.scope_id) == 0 or (limit is not None and limit.max_spend_usd == 0):
            opt.blockers.append("no_capacity_in_effect")
    shared = _shared_caps_in_effect(spec, req.as_of.isoformat())
    if shared or spec.bookings or spec.plan_options or spec.metric_requirements:
        fired.append("R3")

    if spec.plan_options:
        allocations, left = _choose_stated_options(pack, spec, options, room, limits, shared, notes)
        fired.append("R4")
    elif spec.bookings:
        allocations, left = _choose_bookings(pack, spec, options, room, limits, shared, notes)
        fired.append("R4" if req.objective == "max_confirmed_outcomes" else "R5" if req.objective == "net_value" else "R3")
    else:
        allocations, left = _fill_divisible(req.budget_usd, options, room, limits, shared)
        if req.objective == "net_value":
            fired.append("R5")
        if req.objective == "max_confirmed_outcomes":
            fired.append("R4")
    fired.append("R6")
    test_plan = plan_test(test_terms, left)
    if test_plan:
        fired.append("R7")
    return Decision(options, allocations, left, sorted(set(fired), key=lambda r: int(r[1:])), notes, test_plan)


def plan_test(terms, balance: Decimal) -> dict | None:
    """R7: a proposed test is paid from the balance left after the rollout; it never reduces the rollout.

    `terms` are the stated prices, sample sizes and dates (agent.compiler.terms.TrialTerms). Code adds the
    cost (price per arm times arms, plus a one-time fee, or the fixed slot price) and answers three
    separate questions per slot: does the sample fit, does the money fit, does the result settle in time.
    An unknown stays unknown (None); it is never counted as a yes. Returns None when no cost is stated.
    """
    if terms is None or not terms.slots:
        return None
    arms = terms.arms or 2
    deadline = _iso(terms.result_deadline)
    slots = []
    for slot in terms.slots:
        if slot.fixed_total_usd is not None:
            cost = Decimal(str(slot.fixed_total_usd)) + Decimal(str(slot.one_time_fee_usd or 0))
        elif slot.cost_per_arm_usd is not None:
            cost = Decimal(str(slot.cost_per_arm_usd)) * arms + Decimal(str(slot.one_time_fee_usd or 0))
        else:
            cost = None
        sample_ok = (None if not slot.needed_per_arm or slot.available_per_arm is None
                     else slot.needed_per_arm <= slot.available_per_arm)
        days = (ceil(Fraction(slot.needed_per_arm, slot.deliverable_per_arm_per_day))
                if slot.needed_per_arm and slot.deliverable_per_arm_per_day else None)
        start = _iso(slot.start_date)
        settles = (start + timedelta(days=days + slot.review_days_after_delivery)
                   if start and days is not None and slot.review_days_after_delivery is not None else None)
        deadline_ok = None if settles is None or deadline is None else settles <= deadline
        budget_ok = None if cost is None else cost <= balance
        slots.append({"name": slot.name, "cost_usd": None if cost is None else money(cost),
                      "arms": arms, "cost_per_arm_usd": slot.cost_per_arm_usd, "one_time_fee_usd": slot.one_time_fee_usd,
                      "needed_per_arm": slot.needed_per_arm, "available_per_arm": slot.available_per_arm,
                      "delivery_days": days, "result_settles_on": settles.isoformat() if settles else None,
                      "sample_ok": sample_ok, "budget_ok": budget_ok, "deadline_ok": deadline_ok,
                      "feasible": budget_ok is True and sample_ok is not False and deadline_ok is not False})
    priced = [s for s in slots if s["cost_usd"] is not None]
    if not priced:
        return None

    def pick(candidates: list[dict]) -> dict:
        if terms.choose == "cheapest_feasible":
            return min(candidates, key=lambda s: s["cost_usd"])
        return max(candidates, key=lambda s: (s["needed_per_arm"] or 0, s["cost_usd"]))

    feasible = [s for s in priced if s["feasible"]]
    chosen = pick(feasible) if feasible else None
    # Candidate P10: when no slot works, report the slot whose sample can be filled and say what fails.
    shown = chosen or pick([s for s in priced if s["sample_ok"] is not False] or priced)
    cost = Decimal(str(shown["cost_usd"]))
    plan = {"slots": slots, "chosen_slot": chosen["name"] if chosen else None, "reported_slot": shown["name"],
            "arms": arms, "estimated_cost_usd": shown["cost_usd"], "available_for_test_usd": money(balance),
            "fits_budget": cost <= balance, "available_per_arm_usd": money(balance / arms),
            "shortfall_usd": money(max(Decimal(0), cost - balance)),
            "left_after_test_usd": money(balance - cost) if cost <= balance else None}
    if shown["deadline_ok"] is not None:
        plan["fits_deadline"] = shown["deadline_ok"]
        plan["result_deadline"] = deadline.isoformat()
    return plan


def _iso(text: str | None) -> date | None:
    try:
        return date.fromisoformat(text) if text else None
    except ValueError:
        return None


# What this engine implements for each approved rule switch. If the rulebook is changed to another value,
# the engine stops instead of silently applying the old behaviour.
IMPLEMENTED = {
    "null_scope_cap": "no_cap",                                     # R1: decide(), room[scope] is None
    "limit_in_effect": "reported_and_effective_by_as_of",           # R2: loader.resolve_limit_states()
    "limit_sources": "all_apply_latest_version",                    # R3: ad limits, shared caps and scope caps together
    "max_outcomes_ranking": "per_dollar_divisible_total_for_blocks",  # R4: _score_primary(), _choose_bookings()
    "net_value_ranking": "per_dollar",                              # R5: _score_primary()
    "rounding": "half_even_display_exact_compare",                  # R6: cents(), _passes()
    "test_budget": "left_after_rollout",                            # R7: plan_test()
    "video_audio": "transcribe_once_and_cache",                     # R8: agent/media/transcript.py
}


def _require_implemented(rules: Rulebook) -> None:
    different = {name: value for name, value in rules.switches.items() if IMPLEMENTED.get(name) != value}
    if different:
        raise NotImplementedError(f"the rulebook asks for behaviour this engine does not implement: {different}")


def _shared_caps_in_effect(spec: CaseSpec, as_of: str) -> list[tuple[frozenset[str], Decimal]]:
    """For each group of ads, the latest version of the shared cap in effect at as_of (R3)."""
    latest: dict[frozenset[str], tuple[str, Decimal]] = {}
    for cap in spec.shared_caps:
        effective = cap.effective_on or ""
        if effective > as_of:
            continue
        group = frozenset(cap.ad_ids)
        if group not in latest or effective >= latest[group][0]:
            latest[group] = (effective, Decimal(str(cap.amount_usd)))
    return [(group, amount) for group, (_, amount) in latest.items()]


def _fill_divisible(budget: Decimal, options: list[Option], room: dict, limits: dict,
                    shared: list[tuple[frozenset[str], Decimal]]) -> tuple[list[dict], Decimal]:
    """Rank by the objective and fill in order under every limit that applies."""
    shared_left = [[group, amount] for group, amount in shared]
    allocations: list[dict] = []
    ranked = sorted((o for o in options if o.fundable and o.rank is not None),
                    key=lambda o: (-o.rank, _id_number(o.scope_id), _id_number(o.ad_id)))
    for opt in ranked:
        amount = budget
        if room[opt.scope_id] is not None:
            amount = min(amount, room[opt.scope_id])
        limit = limits.get((opt.scope_id, opt.ad_id))
        if limit is not None and limit.max_spend_usd is not None:
            amount = min(amount, limit.max_spend_usd)
        for entry in shared_left:
            if opt.ad_id in entry[0]:
                amount = min(amount, entry[1])
        if amount <= 0:
            continue
        allocations.append({"ad_variant_id": opt.ad_id, "scope": {"scope_id": opt.scope_id},
                            "allocation_usd": money(amount)})
        budget -= amount
        if room[opt.scope_id] is not None:
            room[opt.scope_id] -= amount
        for entry in shared_left:
            if opt.ad_id in entry[0]:
                entry[1] -= amount
    return allocations, budget


def _choose_bookings(pack: EvidencePack, spec: CaseSpec, options: list[Option], room: dict, limits: dict,
                     shared: list[tuple[frozenset[str], Decimal]], notes: list[str]) -> tuple[list[dict], Decimal]:
    """Fixed-price blocks: project each block from its own delivery, then pick by the objective.

    R4: with indivisible blocks compare each option's total projected outcome, not the rate.
    Candidate P18: a block with non-positive projected net value is not bought.
    """
    req = pack.request
    rule = spec.booking_rules[0] if spec.booking_rules else None
    round_down = rule.round_projection_down if rule else True
    at_most_one = rule.at_most_one if rule else False
    by_key = {(o.ad_id, o.scope_id): o for o in options}
    candidates = []
    for booking in spec.bookings:
        opt = by_key.get((booking.ad_id, booking.scope_id))
        price = Decimal(str(booking.price_usd))
        # A block is judged on its own projection, so the historical net-value gate does not apply here.
        if opt is None or set(opt.blockers) - {"net_value_not_positive"} or not opt.outcomes or price > req.budget_usd:
            continue
        cap = room.get(booking.scope_id)
        if cap is not None and price > cap:
            continue
        limit = limits.get((booking.scope_id, booking.ad_id))
        if limit is not None and limit.max_spend_usd is not None and price > limit.max_spend_usd:
            notes.append(f"{booking.ad_id}: the ${money(price)} block is above its ad limit of ${money(limit.max_spend_usd)}")
            continue
        projected = Fraction(price) * opt.outcomes / Fraction(opt.spend)
        if round_down:
            projected = Fraction(floor(projected))
        if req.objective == "net_value":
            score = projected * (opt.unit_value or 0) - Fraction(price)
            opt.primary_value, opt.primary_status = cents(score), "projected"
            if score <= 0:
                notes.append(f"{booking.ad_id}: projected net value {cents(score)} USD is not positive")
                continue
            opt.blockers = [b for b in opt.blockers if b != "net_value_not_positive"]
        elif req.objective == "max_confirmed_outcomes":
            score = projected
            opt.primary_value, opt.primary_status = int(projected), "projected"
        else:
            score = projected / Fraction(price)
        candidates.append((score, price, opt))
    candidates.sort(key=lambda c: (-c[0], _id_number(c[2].scope_id), _id_number(c[2].ad_id)))
    budget = req.budget_usd
    allocations: list[dict] = []
    scope_left = dict(room)
    shared_left = [[group, amount] for group, amount in shared]
    bought: set[tuple[str, str]] = set()
    for _score, price, opt in candidates:
        key = (opt.ad_id, opt.scope_id)
        cap = scope_left.get(opt.scope_id)
        if (price > budget or key in bought or (cap is not None and price > cap)
                or any(opt.ad_id in group and price > left for group, left in shared_left)):
            continue
        allocations.append({"ad_variant_id": opt.ad_id, "scope": {"scope_id": opt.scope_id},
                            "allocation_usd": money(price)})
        bought.add(key)
        budget -= price
        if cap is not None:
            scope_left[opt.scope_id] = cap - price
        for entry in shared_left:
            if opt.ad_id in entry[0]:
                entry[1] -= price
        if at_most_one:
            break
    if not allocations:
        notes.append("no booking block is supported, so the budget stays unallocated")
    return allocations, budget


def _choose_stated_options(pack: EvidencePack, spec: CaseSpec, options: list[Option], room: dict, limits: dict,
                           shared: list[tuple[frozenset[str], Decimal]], notes: list[str]) -> tuple[list[dict], Decimal]:
    """Booking options whose spend and projected counts are stated in the text (bundles included).

    The whole plan is checked, not each ad alone: a placement that fails the limit by itself can be
    part of the best valid plan when the limit applies to the combined rollout. All subsets are
    enumerated (the option lists are short) and the best feasible one is kept.
    """
    from itertools import combinations

    req = pack.request
    limit = Fraction(req.secondary_limit_pct)
    # The stated projection replaces the historical secondary rate and outcome count of a part, nothing else:
    # a creative block, a missing report, an unpoolable arm or no capacity still rule the placement out.
    replaced = {"secondary_limit_failed", "net_value_not_positive"}
    eligible_pairs = {(o.ad_id, o.scope_id) for o in options if not set(o.blockers) - replaced}
    unit_values = {(o.ad_id, o.scope_id): o.unit_value for o in options}
    scopes_of_rule = {r.applies_to for r in spec.metric_requirements if r.db_metric == req.secondary_metric}
    market_limits = [Fraction(str(r.limit_pct)) for r in spec.metric_requirements
                     if r.applies_to == "each_funded_market" and r.limit_pct is not None
                     and (r.db_metric in (None, req.secondary_metric))]
    best: tuple | None = None
    names = [o.name for o in spec.plan_options]
    for size in range(1, len(spec.plan_options) + 1):
        for combo in combinations(spec.plan_options, size):
            chosen = {o.name for o in combo}
            if any(set(o.excludes) & chosen for o in combo):
                continue
            parts = [p for o in combo for p in o.parts]
            if any((p.ad_id, p.scope_id) not in eligible_pairs for p in parts):
                continue
            spend: dict[tuple[str, str], Decimal] = {}
            for p in parts:
                key = (p.ad_id, p.scope_id)
                spend[key] = spend.get(key, Decimal(0)) + Decimal(str(p.spend_usd))
            total = sum(spend.values(), Decimal(0))
            if total > req.budget_usd:
                continue
            if any(lim.max_spend_usd is not None and spend.get((ad, sc), 0) > lim.max_spend_usd
                   for (sc, ad), lim in limits.items()):
                continue
            per_scope: dict[str, Decimal] = {}
            for (_ad, sc), amount in spend.items():
                per_scope[sc] = per_scope.get(sc, Decimal(0)) + amount
            if any(room.get(sc) is not None and amount > room[sc] for sc, amount in per_scope.items()):
                continue
            if any(sum((a for (ad, _), a in spend.items() if ad in group), Decimal(0)) > cap for group, cap in shared):
                continue
            rated = [p for p in parts if p.secondary_numerator is not None and p.secondary_denominator]
            if rated and len(rated) < len(parts):
                continue  # a part without projected counts cannot be shown to meet the limit
            if rated:
                combined_applies = "rollout_combined" in scopes_of_rule or not scopes_of_rule
                if combined_applies and not _passes(sum(p.secondary_numerator for p in rated),
                                                    sum(p.secondary_denominator for p in rated),
                                                    req.secondary_operator, limit):
                    continue
                if "each_funded_option" in scopes_of_rule and not all(
                        _passes(p.secondary_numerator, p.secondary_denominator, req.secondary_operator, limit) for p in rated):
                    continue
                by_scope: dict[str, list[int]] = {}
                for p in rated:
                    pair = by_scope.setdefault(p.scope_id, [0, 0])
                    pair[0] += p.secondary_numerator
                    pair[1] += p.secondary_denominator
                # an extra limit that every funded market must meet on its own
                if not all(_passes(n, d, req.secondary_operator, market_limit)
                           for market_limit in market_limits for n, d in by_scope.values()):
                    continue
            outcomes = sum(Fraction(str(p.projected_outcomes)) for p in parts)
            if req.objective == "net_value":
                if any(unit_values.get((p.ad_id, p.scope_id)) is None for p in parts):
                    continue
                value = sum(Fraction(str(p.projected_outcomes)) * unit_values[(p.ad_id, p.scope_id)] for p in parts) - total
                if value <= 0:
                    continue
            elif req.objective == "cost_per_outcome":
                if outcomes <= 0:
                    continue
                value = outcomes / Fraction(total)  # more outcomes per dollar is a lower cost per outcome
            else:
                value = outcomes
            score = (value, outcomes, -total, tuple(-names.index(o.name) for o in combo))
            if best is None or score > best[0]:
                best = (score, spend, [o.name for o in combo])
    if best is None:
        notes.append("no stated booking option forms a valid plan, so the budget stays unallocated")
        return [], req.budget_usd
    _, spend, chosen_names = best
    notes.append("stated booking options chosen: " + ", ".join(chosen_names) + f" ({best[0][1]} projected outcomes)")
    allocations = [{"ad_variant_id": ad, "scope": {"scope_id": sc}, "allocation_usd": money(amount)}
                   for (ad, sc), amount in sorted(spend.items(), key=lambda kv: (_id_number(kv[0][1]), _id_number(kv[0][0])))]
    return allocations, req.budget_usd - sum(spend.values(), Decimal(0))
