"""The published output contract (problem_statement.md, section "Required Output")."""

import json

OUTPUT_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [c for c in OUTPUT_HEADER if c.endswith("_json")]
METRIC_STATUSES = ("confirmed", "pending", "unavailable", "partial_window", "projected")


def compact_json(value: object) -> str:
    """Single-line JSON, as SUBMISSION.md requires for populated JSON cells."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
