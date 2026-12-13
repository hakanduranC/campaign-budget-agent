"""Plan engine with typed text facts. The CaseSpec items are written by hand here (no model call),
so these tests check the engine's arithmetic and rules, not the compiler's reading."""

import copy

from agent.compiler.spec import EMPTY_SPEC, CaseSpec
from agent.engine.plan import decide
from tests.test_phase1_data import _checked
from tests.test_phase1_data import decide as row_for


def spec_with(**items) -> CaseSpec:
    return CaseSpec(**{**EMPTY_SPEC.model_dump(), **items})


def allocs(decision) -> list[tuple[str, str, float]]:
    return [(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in decision.allocations]


def test_shared_cap_from_the_question_applies_with_the_ad_limits(pack_of, rules):
    caps = [{"source_id": "case_82", "quote": "q", "ad_ids": ["ad_135", "ad_136"], "amount_usd": 133, "effective_on": "2026-09-29"},
            {"source_id": "case_82", "quote": "q", "ad_ids": ["ad_135", "ad_136"], "amount_usd": 110, "effective_on": "2026-10-05"}]
    decision = decide(pack_of("case_82"), spec_with(shared_caps=caps), rules)
    assert allocs(decision) == [("ad_135", "scope_1381", 72.0), ("ad_136", "scope_1382", 38.0)]
    assert decision.unallocated == 15 and "R3" in decision.rules_fired
    without = decide(pack_of("case_82"), EMPTY_SPEC, rules)
    assert sum(a[2] for a in allocs(without)) == 125  # the database alone would overspend the shared cap


def test_indivisible_blocks_compare_total_projected_outcomes(pack_of, rules):
    spec = spec_with(
        bookings=[{"source_id": "ad-limit_713", "quote": "q", "ad_id": "ad_41", "scope_id": "scope_336", "price_usd": 150},
                  {"source_id": "ad-limit_715", "quote": "q", "ad_id": "ad_42", "scope_id": "scope_336", "price_usd": 71}],
        booking_rules=[{"source_id": "case_54", "quote": "q", "at_most_one": True, "no_partial_blocks": True,
                        "round_projection_down": True, "leave_unallocated_if_no_positive_net_value": False}])
    decision = decide(pack_of("case_54"), spec, rules)
    assert allocs(decision) == [("ad_41", "scope_336", 150.0)] and decision.unallocated == 10  # 11 orders beat 7


def _chagee(case_id, limit_a, value_a, limit_b, value_b, scope):
    return spec_with(
        ad_values=[{"source_id": limit_a, "quote": "q", "ad_id": "ad_101", "value_per_outcome_usd": value_a},
                   {"source_id": limit_b, "quote": "q", "ad_id": "ad_102", "value_per_outcome_usd": value_b}],
        bookings=[{"source_id": limit_a, "quote": "q", "ad_id": "ad_101", "scope_id": scope, "price_usd": 135},
                  {"source_id": limit_b, "quote": "q", "ad_id": "ad_102", "scope_id": scope, "price_usd": 135}],
        booking_rules=[{"source_id": case_id, "quote": "q", "at_most_one": True, "no_partial_blocks": True,
                        "round_projection_down": True, "leave_unallocated_if_no_positive_net_value": True}])


def test_booking_with_values_from_text_picks_the_higher_projected_net(pack_of, rules):
    decision = decide(pack_of("case_59"), _chagee("case_59", "ad-limit_737", 9.20, "ad-limit_739", 6.30, "scope_340"), rules)
    assert allocs(decision) == [("ad_101", "scope_340", 135.0)]
    values = {o.ad_id: o.primary_value for o in decision.options}
    assert values == {"ad_101": 46.65, "ad_102": 26.0}


def test_no_booking_is_bought_when_every_projected_net_value_is_negative(pack_of, rules):
    decision = decide(pack_of("case_470"), _chagee("case_470", "ad-limit_740", 5.85, "ad-limit_742", 7.10, "scope_564"), rules)
    assert decision.allocations == [] and decision.unallocated == 135
    assert {o.ad_id: o.primary_value for o in decision.options} == {"ad_101": -35.25, "ad_102": -44.0}


def _stripe(case_id, scope, known):
    return spec_with(bounded_pending=[{"source_id": case_id, "quote": "q", "ad_id": "ad_191", "scope_id": scope,
                                       "cohort_size": 100, "reviewed": 98, "known_failures": known, "unresolved": 2,
                                       "worst_case_must_pass": True}])


def test_pending_audit_with_bounds_is_funded_only_if_the_worst_case_passes(pack_of, rules):
    ok = decide(pack_of("case_642"), _stripe("case_642", "scope_1462", 0), rules)
    assert allocs(ok) == [("ad_191", "scope_1462", 140.0)]  # worst case 2/100 equals the 2% limit
    spanish = next(o for o in ok.options if o.ad_id == "ad_191")
    assert spanish.secondary_status == "pending" and spanish.secondary_value is None and spanish.meets_limit is True
    assert spanish.bounds["worst_case_pct"] == 2.0
    risky = decide(pack_of("case_643"), _stripe("case_643", "scope_1464", 1), rules)
    assert allocs(risky) == [("ad_107", "scope_1464", 140.0)]  # worst case 3/100: fund the settled alternative
    assert next(o for o in risky.options if o.ad_id == "ad_191").meets_limit is None


def test_second_quality_condition_from_the_question_must_also_pass(pack_of, rules):
    pack = pack_of("case_382")
    structured_only = decide(pack, EMPTY_SPEC, rules)
    spec = spec_with(metric_requirements=[{"source_id": "case_382", "quote": "q", "description": "zero live-mode misroutes",
                                           "db_metric": "live_mode_misrouting_rate", "operator": "==", "limit_pct": None,
                                           "limit_count": 0, "applies_to": "each_funded_option"}])
    decision = decide(pack, spec, rules)
    assert allocs(decision) == allocs(structured_only) == [("ad_107", "scope_525", 140.0)]
    checked = next(o for o in decision.options if o.ad_id == "ad_107").extra_checks[0]
    assert checked["passes"] is True and checked["value"] == "0/376"


def test_dashboard_count_does_not_replace_the_signed_count(pack_of, rules):
    def roles(report_id):
        return spec_with(report_roles=[{"source_id": report_id, "quote": "q", "report_id": report_id,
                                        "role": "operational_dashboard"}])
    assert allocs(decide(pack_of("case_164"), roles("outcome-report_5212"), rules)) == [("ad_01", "scope_400", 120.0)]
    assert allocs(decide(pack_of("case_323"), roles("outcome-report_5211"), rules)) == [("ad_05", "scope_490", 120.0)]
    naive = decide(pack_of("case_323"), EMPTY_SPEC, rules)  # without the role the 27-request dashboard row wins
    assert allocs(naive) == [("ad_01", "scope_490", 120.0)]


def test_minimum_confirmed_outcomes_blocks_small_cohorts(pack_of, rules):
    pack = pack_of("case_43")
    spec = spec_with(min_outcomes=[{"source_id": "case_43", "quote": "q", "minimum_confirmed_outcomes": 10_000}])
    assert decide(pack, spec, rules).allocations == []


def test_future_values_are_sealed(pack_of):
    pack = pack_of("case_59")
    late = [r for r in pack.outcome_reports if not r.visible]
    assert late and all(r.count is None and r.measurement_definition is None for r in late)
    hidden = [lim for lim in pack.ad_limits if lim.state == "not_yet_reported"]
    assert hidden and all(lim.reason is None and lim.max_spend_usd is None for lim in hidden)


def test_evaluator_catches_split_placement_and_negative_remainder(pack_of, rules):
    row, _ = row_for(pack_of("case_62"), rules)
    split = copy.deepcopy(row)  # 62 USD limit, bought as 62 + 30 in two rows
    split["allocations_json"].append({"ad_variant_id": "ad_136", "scope": {"scope_id": "scope_675"}, "allocation_usd": 30})
    split["unallocated_budget_usd"] = 33
    assert any("exceeds the limit" in f for f in _checked("case_62", split).failed)
    negative = copy.deepcopy(row)
    negative["allocations_json"][0]["allocation_usd"] = 62
    negative["allocations_json"].append({"ad_variant_id": "ad_135", "scope": {"scope_id": "scope_674"}, "allocation_usd": 70})
    negative["unallocated_budget_usd"] = -7
    assert any("negative" in f for f in _checked("case_62", negative).failed)


def test_evaluator_flags_spend_that_structured_columns_do_not_support(pack_of, rules):
    decision = decide(pack_of("case_642"), _stripe("case_642", "scope_1462", 0), rules)
    from agent.output.render import output_row
    verdict = _checked("case_642", output_row(pack_of("case_642"), decision))
    assert verdict.verdict == "REVIEW" and any(r.startswith("US:") and "pending" in r for r in verdict.review)


def _starbucks(case_id, sea, bos, market_cap=None):
    def part(ad, scope, spend, outcomes, num, den):
        return {"ad_id": ad, "scope_id": scope, "spend_usd": spend, "projected_outcomes": outcomes,
                "secondary_numerator": num, "secondary_denominator": den}
    options = [
        {"source_id": case_id, "quote": "q", "name": "Seattle video", "parts": [part("ad_13", sea, 60, 12, 3, 20)], "excludes": ["Two-market bundle"]},
        {"source_id": case_id, "quote": "q", "name": "Boston text", "parts": [part("ad_12", bos, 60, 8, 1, 20)], "excludes": ["Two-market bundle"]},
        {"source_id": case_id, "quote": "q", "name": "Two-market bundle",
         "parts": [part("ad_13", sea, 42, 10, 1, 12), part("ad_12", bos, 58, 7, 1, 18)], "excludes": ["Seattle video", "Boston text"]}]
    rules_ = [{"source_id": case_id, "quote": "q", "description": "rollout", "db_metric": "seven_day_uninstall_rate",
               "operator": "<=", "limit_pct": 10, "limit_count": None, "applies_to": "rollout_combined"}]
    if market_cap:
        rules_.append({"source_id": case_id, "quote": "q", "description": "market", "db_metric": "seven_day_uninstall_rate",
                       "operator": "<=", "limit_pct": market_cap, "limit_count": None, "applies_to": "each_funded_market"})
    return spec_with(plan_options=options, metric_requirements=rules_)


def test_plan_level_limit_allows_a_placement_that_fails_alone(pack_of, rules):
    pack = pack_of("case_293")
    scopes = {o.ad_id: o.scope_id for o in decide(pack, EMPTY_SPEC, rules).options}
    decision = decide(pack, _starbucks("case_293", scopes["ad_13"], scopes["ad_12"]), rules)
    assert sorted(a[2] for a in allocs(decision)) == [60.0, 60.0] and decision.unallocated == 0  # 20 orders, 4/40 = 10%


def test_per_market_limit_switches_the_plan_to_the_bundle(pack_of, rules):
    pack = pack_of("case_442")
    scopes = {o.ad_id: o.scope_id for o in decide(pack, EMPTY_SPEC, rules).options}
    decision = decide(pack, _starbucks("case_442", scopes["ad_13"], scopes["ad_12"], market_cap=12), rules)
    assert sorted(a[2] for a in allocs(decision)) == [42.0, 58.0] and decision.unallocated == 20  # Seattle alone is 15%


def test_engine_refuses_a_rulebook_value_it_does_not_implement(pack_of, rules):
    import dataclasses

    import pytest
    changed = dataclasses.replace(rules, switches={**rules.switches, "null_scope_cap": "zero_cap"})
    with pytest.raises(NotImplementedError):
        decide(pack_of("case_62"), EMPTY_SPEC, changed)
