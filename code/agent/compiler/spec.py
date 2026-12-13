"""CaseSpec: the closed vocabulary the text compiler may use (pipeline stage A2).

The model reads free text (the question, limit reasons, measurement definitions, A/B notes) and
returns only these typed items. Every item carries a verbatim quote and the id of the record it
came from, so code can check it (stage A3). The model never decides money: it states what the
text says, and the engine applies it.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str = Field(description="case id when the quote is from the question, else the record id")
    quote: str = Field(description="verbatim text copied from the source, one sentence or clause")


class ReportRole(Item):
    report_id: str
    role: Literal["authoritative", "operational_dashboard", "placeholder", "planning_claim"] = Field(
        description="authoritative: the signed or final count the request asks for; operational_dashboard: "
                    "a different measurement (other window, duplicates, unverified); placeholder: a display "
                    "value that is not a measured count; planning_claim: a deck or plan crediting outcomes")


class SharedCap(Item):
    ad_ids: list[str]
    amount_usd: float
    effective_on: str | None = Field(description="ISO date when this version took effect, if stated")


class AdValue(Item):
    ad_id: str
    value_per_outcome_usd: float = Field(description="contribution or value per qualifying outcome, before incentives")


class Booking(Item):
    ad_id: str
    scope_id: str
    price_usd: float = Field(description="full price of one indivisible booking block")


class OptionPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_id: str
    scope_id: str
    spend_usd: float
    projected_outcomes: float
    secondary_numerator: int | None = Field(description="projected count of the secondary event (e.g. uninstalls)")
    secondary_denominator: int | None = Field(description="projected base of the secondary rate (e.g. installs)")


class PlanOption(Item):
    name: str
    parts: list[OptionPart] = Field(description="one part per placement; a bundle has several parts")
    excludes: list[str] = Field(description="names of other options that cannot be bought together with this one")


class BookingRules(Item):
    at_most_one: bool
    no_partial_blocks: bool
    round_projection_down: bool
    leave_unallocated_if_no_positive_net_value: bool


class MetricRequirement(Item):
    description: str
    db_metric: str | None = Field(description="exact metric name from SECONDARY REPORTS that measures it, if any")
    operator: Literal["<=", ">=", "=="]
    limit_pct: float | None
    limit_count: int | None
    applies_to: Literal["each_funded_option", "each_funded_market", "rollout_combined"]


class MinOutcomes(Item):
    minimum_confirmed_outcomes: int


class PendingPolicy(Item):
    policy: Literal["defer_pending_use_settled_alternative"]


class BoundedPending(Item):
    ad_id: str
    scope_id: str
    cohort_size: int
    reviewed: int
    known_failures: int
    unresolved: int
    worst_case_must_pass: bool


class CreativeRequirement(Item):
    scope_id: str | None
    requirement: str = Field(description="what the placement requires or forbids, in plain words")
    kind: Literal["copy_language", "copy_text", "cta", "visual_content", "audio", "playback_window", "crop", "other"]
    gate: bool = Field(description="true when the text makes this a condition for an ad to run or be funded now; "
                                   "false when it only constrains a proposed future test or a recommendation")


class TestBudget(Item):
    cost_per_arm_usd: float | None = Field(description="media cost or minimum per test arm, if stated")
    total_cost_usd: float | None = Field(description="cost of the whole test, if stated as one amount")
    arms: int | None = Field(description="number of arms, if stated")
    scope_id: str | None = Field(description="the market the test would run in, if it is one of the SCOPES")


class TestSlot(Item):
    name: str
    cost_usd: float = Field(description="total price of the slot")
    needed_per_arm: int | None = Field(description="minimum people needed in each arm")
    available_per_arm: int | None = Field(description="people available for each arm over the whole slot")
    deliverable_per_arm_per_day: int | None = Field(description="people per arm that can be delivered each day")
    scope_id: str | None


class TestTiming(Item):
    start_date: str | None = Field(description="ISO date the test starts")
    review_days_after_delivery: int | None = Field(description="full days needed after delivery before results settle")
    result_deadline: str | None = Field(description="ISO date by which the result must be settled")
    choose: Literal["largest_feasible", "cheapest_feasible", "unspecified"]


class ApprovedEdit(Item):
    ad_ids: list[str] = Field(description="ads the edit is approved for; empty when it applies to every ad using the asset")
    kind: Literal["crop_keep_top", "crop_keep_bottom", "crop_keep_left", "crop_keep_right", "other"]
    fraction: float | None = Field(description="for a crop: the kept share of the image, between 0 and 1")
    description: str = Field(description="the approved change to the creative, in plain words")


class Pooling(Item):
    comparison_id: str
    arm_id: str
    pooling: Literal["verified_disjoint", "no_contradiction", "invalid_overlap_or_outside_roster"]


class CaseSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    report_roles: list[ReportRole]
    shared_caps: list[SharedCap]
    ad_values: list[AdValue]
    bookings: list[Booking]
    plan_options: list[PlanOption]
    booking_rules: list[BookingRules]
    metric_requirements: list[MetricRequirement]
    min_outcomes: list[MinOutcomes]
    pending_policies: list[PendingPolicy]
    bounded_pending: list[BoundedPending]
    creative_requirements: list[CreativeRequirement]
    approved_edits: list[ApprovedEdit]
    test_budgets: list[TestBudget]
    test_slots: list[TestSlot]
    test_timing: list[TestTiming]
    pooling: list[Pooling]
    asks: list[str] = Field(description="each thing the question asks to be answered, one short line each")
    unmapped: list[str] = Field(description="rule sentences that could change the plan and that no item type can express")


EMPTY_SPEC = CaseSpec(report_roles=[], shared_caps=[], ad_values=[], bookings=[], plan_options=[], booking_rules=[],
                      metric_requirements=[], min_outcomes=[], pending_policies=[], bounded_pending=[],
                      creative_requirements=[], approved_edits=[], test_budgets=[], test_slots=[], test_timing=[], pooling=[], asks=[], unmapped=[])
