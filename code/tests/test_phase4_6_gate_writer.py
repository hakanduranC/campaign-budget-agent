"""Creative gate, test numbers (R7), grounding and writer validation. No model is called:
model answers are written by hand, so these tests check what code does with them."""

from decimal import Decimal

from agent.compiler.card import build_card
from agent.compiler.compile import ground
from agent.compiler.terms import Quote, SlotTerms, TrialTerms, ground_terms
from agent.engine.plan import decide, plan_test
from agent.gate.creative import GateResult, blocked_ads, build_request, needs_approved_edit, unverified
from agent.media import assets
from agent.output.render import output_row
from agent.pipeline import Settings, process
from agent.writer import write
from runtime import paths
from runtime.llm import LLMResponse
from tests.test_phase2_engine import allocs, spec_with

LOCATION = {"source_id": "case_638", "quote": "displays no other store address", "scope_id": None,
            "requirement": "no other store address is visible", "kind": "visual_content", "gate": True}
CROP = {"source_id": "case_638", "quote": "display only the top 76% of the image", "ad_ids": [], "kind": "crop_keep_top",
        "fraction": 0.76, "description": "signed crop: top 76% of the image"}


def check(ad_id, as_delivered, with_edit=None):
    return {"ad_id": ad_id, "scope_id": None, "requirement": "no other store address", "observed": "address panel",
            "reference": "lower panel",
            "as_delivered": as_delivered, "with_approved_edit": with_edit, "approved_edit": "top 76%" if with_edit else None}


def test_an_ad_is_blocked_only_by_an_observed_failure_in_every_usable_version():
    gate = GateResult(checks=[check("ad_1", "fails", "meets"), check("ad_2", "fails"), check("ad_3", "cannot_verify"),
                              check("ad_4", "meets"), check("ad_5", "not_applicable"), check("ad_6", "fails", "cannot_verify")],
                      asset_notes=[])
    blocked = blocked_ads(gate)
    assert set(blocked) == {("ad_2", None), ("ad_6", None)}
    assert blocked[("ad_2", None)][0].startswith("creative_requirement_failed")
    assert [n.split(":")[0] for n in unverified(gate)] == ["ad_3", "ad_6"]  # noted for review, not blocked (P20)
    assert needs_approved_edit(gate) == {"ad_1": "top 76%"}
    assert blocked_ads(None) == {}


def test_one_version_must_meet_every_requirement():
    crop_fixes_one = GateResult(checks=[check("ad_1", "fails", "meets"), check("ad_1", "meets", "fails")], asset_notes=[])
    assert set(blocked_ads(crop_fixes_one)) == {("ad_1", None)}  # full image fails one rule, the crop fails the other
    scoped = GateResult(checks=[{**check("ad_1", "fails"), "scope_id": "scope_2"}, check("ad_1", "meets")], asset_notes=[])
    assert set(blocked_ads(scoped)) == {("ad_1", "scope_2")}  # blocked only where the requirement applies


def test_creative_block_removes_the_ad_from_the_plan(pack_of, rules):
    pack = pack_of("case_639")
    free = decide(pack, spec_with(), rules)
    assert allocs(free) == [("ad_188", "scope_1455", 150.0)]
    gated = decide(pack, spec_with(), rules, {("ad_188", None): ["creative_requirement_failed: address"],
                                               ("ad_71", "scope_1455"): ["creative_requirement_failed: address"]})
    assert gated.allocations == [] and gated.unallocated == 150
    assert all("creative_requirement_failed" in o.blockers for o in gated.options)
    elsewhere = decide(pack, spec_with(), rules, {("ad_188", "scope_1"): ["creative_requirement_failed: address"]})
    assert allocs(elsewhere) == allocs(free)  # a block tied to another scope does not touch this placement


def test_gate_request_shows_the_full_image_and_the_approved_crop_without_file_names(pack_of):
    pack = pack_of("case_638")
    request = build_request(pack, spec_with(creative_requirements=[LOCATION], approved_edits=[CROP]),
                            [("ad_71", "scope_1453"), ("ad_188", "scope_1453")], paths.DATASET_DIR, "claude-sonnet-5-5")
    labels = [label for _, _, label in request.images]
    assert labels == ["ASSET A full image (as delivered)", "ASSET A approved crop: only the top 76% of the image"]
    assert ".jpg" not in request.prompt and "scooping-parlour" not in request.prompt  # a file name is not evidence
    from PIL import Image
    full, crop = (Image.open(path).size for _, path, _ in request.images)
    assert abs(crop[1] / crop[0] - 0.76 * full[1] / full[0]) < 0.01


def test_gate_request_shows_only_frames_inside_each_delivery_window(pack_of):
    pack = pack_of("case_228")
    requirement = {**LOCATION, "source_id": "ad-limit_813", "quote": "viewers must see the populated weekly shift schedule"}
    request = build_request(pack, spec_with(creative_requirements=[requirement]),
                            [("ad_198", "scope_1174"), ("ad_199", "scope_1174")], paths.DATASET_DIR, "claude-sonnet-5-5")
    assert "played window of delivery_2090 (ad_199): 00:00.0-00:05.2" in request.prompt
    assert "played window of delivery_2091 (ad_198): 00:06.3-00:11.5" in request.prompt
    labels = [label for _, _, label in request.images]
    assert all("inside the played window of delivery_209" in label for label in labels)
    assert 14 <= len(labels) <= 18
    assert any("frame at 00:00.1" in label for label in labels) and any("frame at 00:06.5" in label for label in labels)


def test_sample_times_stay_inside_the_window():
    times = assets.sample_times(6300, 11500, limit=8)
    assert len(times) == 8 and min(times) > 6300 and max(times) < 11500
    assert assets.sample_times(500, 500) == []


def slot(name, **values):
    base = {"name": name, "cost_per_arm_usd": None, "one_time_fee_usd": None, "fixed_total_usd": None, "needed_per_arm": None,
            "available_per_arm": None, "deliverable_per_arm_per_day": None, "start_date": None, "review_days_after_delivery": None}
    return {**base, **values}


def terms_of(slots, deadline=None, arms=None, choose="largest_feasible"):
    return TrialTerms(arms=arms, slots=slots, result_deadline=deadline, choose=choose, quotes=[])


def test_slot_feasibility_follows_the_stated_day_counting():
    slots = [slot("Standard", fixed_total_usd=28, needed_per_arm=24, available_per_arm=30, deliverable_per_arm_per_day=12,
                  start_date="2026-02-22", review_days_after_delivery=2),
             slot("Accelerated", fixed_total_usd=22, needed_per_arm=16, available_per_arm=17, deliverable_per_arm_per_day=16,
                  start_date="2026-02-22", review_days_after_delivery=2)]
    plan = plan_test(terms_of(slots, "2026-02-25"), Decimal(30))
    by_name = {s["name"]: s for s in plan["slots"]}
    assert by_name["Standard"]["result_settles_on"] == "2026-02-26" and not by_name["Standard"]["feasible"]
    assert by_name["Accelerated"]["result_settles_on"] == "2026-02-25" and by_name["Accelerated"]["feasible"]
    assert plan["chosen_slot"] == "Accelerated" and plan["estimated_cost_usd"] == 22 and plan["fits_budget"]
    assert plan["fits_deadline"] is True
    # the twin case: the fast slot has too few people, the standard slot settles a day late (P10: report it)
    slots[1]["available_per_arm"] = 13
    late = plan_test(terms_of(slots, "2026-02-25"), Decimal(30))
    assert late["chosen_slot"] is None and late["reported_slot"] == "Standard"
    assert late["estimated_cost_usd"] == 28 and late["fits_budget"] is True and late["fits_deadline"] is False


def test_test_cost_adds_arms_and_the_one_time_fee_and_is_checked_against_the_balance():
    fits = plan_test(terms_of([slot("test", cost_per_arm_usd=25)]), Decimal(60))
    assert fits["estimated_cost_usd"] == 50 and fits["fits_budget"] and fits["left_after_test_usd"] == 10
    assert "fits_deadline" not in fits  # no deadline was stated, so none is claimed
    short = plan_test(terms_of([slot("test", cost_per_arm_usd=25)]), Decimal(30))
    assert not short["fits_budget"] and short["shortfall_usd"] == 20 and short["available_per_arm_usd"] == 15
    fee = plan_test(terms_of([slot("test", cost_per_arm_usd=22, one_time_fee_usd=6)]), Decimal(17))
    assert fee["estimated_cost_usd"] == 50 and fee["shortfall_usd"] == 33
    assert plan_test(None, Decimal(30)) is None and plan_test(terms_of([slot("test")]), Decimal(30)) is None


def test_unknown_timing_is_never_counted_as_fitting_the_deadline():
    plan = plan_test(terms_of([slot("test", fixed_total_usd=20, needed_per_arm=10, available_per_arm=12)], "2026-03-01"), Decimal(30))
    assert plan["fits_budget"] is True and "fits_deadline" not in plan


def test_test_terms_need_real_quotes_for_every_number():
    sources = {"case_1": "A useful comparison requires at least $27 of media per arm. Setup is $6 once.",
               "ad-limit_9": "The separate New York test slot is January 28."}
    good = TrialTerms(arms=None, slots=[slot("test", cost_per_arm_usd=27, one_time_fee_usd=6, start_date="2026-01-28")],
                     result_deadline=None, choose="unspecified",
                     quotes=[{"source_id": "case_1", "quote": "at least $27 of media per arm. Setup is $6 once."},
                             {"source_id": "ad-limit_9", "quote": "The separate New York test slot is January 28."}])
    assert ground_terms(good, sources)[0] is good
    invented = good.model_copy(update={"slots": [SlotTerms(**slot("test", fixed_total_usd=60))]})
    assert ground_terms(invented, sources)[0] is None  # a total the text never states is refused
    wrong_quote = good.model_copy(update={"quotes": [Quote(source_id="case_1", quote="costs $27 per arm and $6 setup")]})
    assert ground_terms(wrong_quote, sources)[0] is None


def test_grounding_rejects_invented_quotes_ids_and_amounts(pack_of):
    pack = pack_of("case_638")
    _, sources = build_card(pack)
    good = {**CROP}
    spec = spec_with(
        approved_edits=[good, {**CROP, "quote": "the crop keeps the top 80% of the image"}],
        ad_values=[{"source_id": "case_638", "quote": "Check the address visible in the asset", "ad_id": "ad_71",
                    "value_per_outcome_usd": 9.0}],
        shared_caps=[{"source_id": "case_638", "quote": "Check the address visible in the asset", "ad_ids": ["ad_999"],
                      "amount_usd": 5, "effective_on": None}],
        pooling=[{"source_id": "ab-test_638 | arm_02 | delivery_2469", "quote": "The assigned treatment has multiple deliveries.",
                  "comparison_id": "ab-test_638", "arm_id": "arm_02", "pooling": "no_contradiction"}])
    kept, rejected = ground(spec, pack, sources)
    assert len(kept.approved_edits) == 1 and len(kept.pooling) == 1  # separators in a source name do not matter
    assert kept.ad_values == [] and kept.shared_caps == []
    assert sorted(r["problem"].split(" ")[0] for r in rejected) == ["quote", "unknown", "value_per_outcome_usd"]


def test_writer_cannot_change_budget_fields_or_use_unknown_ids(pack_of, rules):
    pack = pack_of("case_638")
    decision = decide(pack, spec_with(), rules, None, terms_of([slot("test", cost_per_arm_usd=25)]))
    row = output_row(pack, decision)
    refs_before = len(row["evidence_refs_json"])
    written = write.Written(
        rationale="Fund ad_188.",
        comparisons=[
            {"status": "analyzed", "comparison_id": "ab-test_638", "arms": ["control", "treatment"], "varied": ["language"],
             "held_fixed": ["media"], "finding": "f", "decision_rule": None},
            {"status": "analyzed", "comparison_id": "ab-test_999", "arms": ["a"], "varied": [], "held_fixed": [],
             "finding": "f", "decision_rule": None},
            {"status": "proposed", "comparison_id": "ab-test_638", "arms": ["A", "B"], "varied": ["crop"], "held_fixed": ["copy"],
             "finding": None, "decision_rule": "switch if cheaper"}],
        creative_recommendations=[
            {"ad_variant_id": "ad_188", "element": "crop", "reference": None, "proposed_change": "use the crop", "reason": "r",
             "source_id": "video-segment_999"},
            {"ad_variant_id": "ad_999", "element": "x", "reference": None, "proposed_change": "y", "reason": None, "source_id": None},
            {"ad_variant_id": None, "element": "new idea", "reference": None, "proposed_change": "z", "reason": None,
             "source_id": None}],
        evidence=[{"source_id": "ad_188", "detail": "copy names Panchvati"}, {"source_id": "outcome-report_999999", "detail": "x"}])
    removed = write.apply(written, row, pack, decision)
    analyzed, proposed = row["comparisons_json"]
    assert analyzed["arms"] == ["arm_01", "arm_02"] and proposed["comparison_id"] is None
    assert proposed["estimated_cost_usd"] == 50 and proposed["available_for_test_usd"] == 0 and proposed["fits_budget"] is False
    assert [r["ad_variant_id"] for r in row["creative_recommendations_json"]] == ["ad_188", None]
    assert "source_id" not in row["creative_recommendations_json"][0]
    assert len(row["evidence_refs_json"]) == refs_before + 1 and len(removed) == 4
    assert row["allocations_json"] == decision.allocations  # money is untouched


class FailingClient:
    backend = "test"

    def complete(self, request):
        return LLMResponse(None, 0, 0, error="limit reached")


def test_a_failed_model_never_stops_a_case_and_marks_it_for_review(pack_of, rules):
    pack = pack_of("case_638")
    row, trace = process(pack, rules, Settings(client=FailingClient()), paths.DATASET_DIR)
    plain = output_row(pack, decide(pack, spec_with(), rules))
    assert row["rationale"]
    assert trace["status"] == "REVIEW" and len(trace["review_reasons"]) == 2
    assert plain["allocations_json"] and row["allocations_json"] == []  # fail closed: unread text authorizes nothing


def test_an_arm_that_cannot_be_pooled_is_not_represented_by_one_delivery(pack_of, rules):
    """The second delivery of the treatment arm ran in an ineligible scope and overlaps the first (review M02)."""
    pack = pack_of("case_52")
    arm = next(r for r in pack.ab_rows if r.arm_id == "arm_02")
    invalid = [{"source_id": arm.comparison_id, "quote": "q", "comparison_id": arm.comparison_id, "arm_id": "arm_02",
                "pooling": "invalid_overlap_or_outside_roster"}]
    decision = decide(pack, spec_with(pooling=invalid), rules)
    treatment = next(o for o in decision.options if o.ad_id == "ad_167")
    assert "arm_cannot_be_pooled" in treatment.blockers and len(treatment.delivery_ids) == 1
    assert treatment.primary_status == "unavailable" and treatment.primary_value is None and treatment.meets_limit is None
    assert allocs(decision) == [("ad_71", "scope_191", 150.0)]
    unmarked = decide(pack, spec_with(), rules)  # without the note the single delivery is an ordinary option
    assert not next(o for o in unmarked.options if o.ad_id == "ad_167").blockers


def test_a_value_quoted_from_a_limit_must_belong_to_that_limits_ad(pack_of):
    pack = pack_of("case_59")
    _, sources = build_card(pack)
    limit = next(lim for lim in pack.ad_limits if lim.state == "current" and lim.reason and "9.20" in lim.reason)
    other = next(a.ad_id for a in pack.ads if a.ad_id != limit.ad_id)
    quote = limit.reason[limit.reason.index("$9.20") - 20: limit.reason.index("$9.20") + 5]
    right = {"source_id": limit.limit_id, "quote": quote, "ad_id": limit.ad_id, "value_per_outcome_usd": 9.20}
    swapped = {**right, "ad_id": other}
    kept, rejected = ground(spec_with(ad_values=[right, swapped]), pack, sources)
    assert [v.ad_id for v in kept.ad_values] == [limit.ad_id]
    assert "is about" in rejected[0]["problem"]


def test_a_number_is_not_found_inside_another_number():
    from agent.compiler.compile import _number_in
    assert _number_in(9.2, "worth $9.20 each") and not _number_in(9, "worth $9.20 each")
    assert not _number_in(9, "on 2026-09-01") and not _number_in(19, "scope_19 only")
    assert _number_in(0, "Require zero live-mode misroutes") and _number_in(76, "the top 76% of its height")


def test_a_booking_above_its_ad_limit_is_not_bought(pack_of, rules):
    pack = pack_of("case_54")
    rule = [{"source_id": "case_54", "quote": "q", "at_most_one": True, "no_partial_blocks": True,
             "round_projection_down": True, "leave_unallocated_if_no_positive_net_value": False}]
    limit = next(lim for lim in pack.ad_limits if lim.state == "current" and lim.ad_id == "ad_42")
    too_big = [{"source_id": "s", "quote": "q", "ad_id": "ad_42", "scope_id": limit.scope_id,
                "price_usd": float(limit.max_spend_usd) + 1}]
    decision = decide(pack, spec_with(bookings=too_big, booking_rules=rule), rules)
    assert decision.allocations == [] and any("above its ad limit" in n for n in decision.notes)


def test_a_needed_gate_without_an_answer_holds_the_placements(pack_of, rules):
    class GateFails:
        backend = "test"

        def __init__(self, compile_answer):
            self.compile_answer = compile_answer

        def complete(self, request):
            if request.stage == "compile":
                return LLMResponse(self.compile_answer, 0, 0)
            return LLMResponse(None, 0, 0, error="no answer")

    pack = pack_of("case_639")
    spec = spec_with(creative_requirements=[{**LOCATION, "source_id": "case_639"}])
    row, trace = process(pack, rules, Settings(client=GateFails(spec.model_dump()), stages=("compile", "gate")),
                         paths.DATASET_DIR)
    assert row["allocations_json"] == [] and trace["status"] == "REVIEW"
    assert any("held" in reason for reason in trace["review_reasons"])
