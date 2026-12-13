"""Typed evidence contracts for the agent pipeline.

One EvidencePack holds everything retrieved for one request. Records keep their natural grain
(one row per report, per limit version, per delivery); nothing is pre-joined, so spend and
counts cannot be multiplied by accident.
"""

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

RetrievedBy = Literal["case_scope", "named_id", "peer_campaign"]
LimitState = Literal["current", "superseded", "future_known", "not_yet_reported"]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class Request(Frozen):
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: Decimal
    objective: str
    success_event: str
    outcome_value_usd: Decimal | None
    incentive_cost_usd: Decimal | None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: Decimal


class Scope(Frozen):
    scope_id: str
    case_id: str | None  # None marks a peer scope
    country: str | None = None
    region: str | None = None
    audience: str | None = None
    platform: str | None = None
    channel: str | None = None
    device: str | None = None
    os: str | None = None
    language: str | None = None
    age_band: str | None = None
    eligible: bool | None
    max_spend_usd: Decimal | None  # None on an eligible scope means no scope-level cap (R1)


class Ad(Frozen):
    ad_id: str
    campaign_id: str
    ad_copy: str | None = None
    cta: str | None = None
    media_path: str | None = None
    ad_source: str
    brand: str | None = None


class Delivery(Frozen):
    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: date
    spend_usd: Decimal
    impressions: int | None = None
    clicks: int | None = None
    interactions: int | None = None
    video_starts: int | None = None
    retrieved_by: RetrievedBy


class OutcomeReport(Frozen):
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None  # None = pending, 0 = measured zero
    reported_on: date
    settles_on: date | None = None
    measurement_definition: str | None = None
    visible: bool  # reported_on <= as_of (inclusive cutoff)


class SecondaryReport(Frozen):
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int | None = None
    reported_on: date
    settles_on: date | None = None
    visible: bool


class AdLimit(Frozen):
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Decimal | None
    remaining_capacity: int | None = None
    effective_on: date
    reported_on: date
    reason: str | None = None
    state: LimitState


class ABRow(Frozen):
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str | None = None
    changed_element: str | None = None
    held_fixed: str | None = None
    reported_on: date
    visible: bool


class VideoSegment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")
    delivery_id: str


class EvidencePack(Frozen):
    request: Request
    brief_path: str | None
    scopes: list[Scope]
    ads: list[Ad]
    deliveries: list[Delivery]
    outcome_reports: list[OutcomeReport]
    secondary_reports: list[SecondaryReport]
    ad_limits: list[AdLimit]
    ab_rows: list[ABRow]
    video_segments: list[VideoSegment]
