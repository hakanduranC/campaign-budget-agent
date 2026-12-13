"""Contract checks: does output.csv have the published shape (SUBMISSION.md, dataset/output_json.md)?

File level: exact header, LF line endings, one record per scored request.
Row level: field names and value types of every JSON cell, compact single-line JSON.
"""

import json
from pathlib import Path

from contracts.output import JSON_COLUMNS, METRIC_STATUSES, OUTPUT_HEADER, compact_json


def file_problems(output_csv: Path, header: list[str], case_ids: list[str], expected: set[str]) -> list[str]:
    problems = []
    data = output_csv.read_bytes()
    if b"\r\n" in data:
        problems.append("the file has CRLF line endings (LF is required)")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        problems.append("the file is not valid UTF-8")
    if header != OUTPUT_HEADER:
        problems.append(f"the header differs from the contract: {header}")
    duplicates = sorted({c for c in case_ids if case_ids.count(c) > 1})
    if duplicates:
        problems.append(f"duplicate rows for {duplicates[:5]}")
    extra = sorted(set(case_ids) - expected)
    if extra:
        problems.append(f"rows for unknown case ids {extra[:5]}")
    missing = sorted(expected - set(case_ids))
    if missing:
        problems.append(f"{len(missing)} scored requests have no row, e.g. {missing[:5]}")
    return problems


def _metric(metric: object, name: str, secondary: bool) -> list[str]:
    if not isinstance(metric, dict):
        return [f"{name} is not an object"]
    problems = [f"{name}.{key} is missing" for key in ("name", "value", "unit", "status") if key not in metric]
    if metric.get("status") not in METRIC_STATUSES:
        problems.append(f"{name}.status {metric.get('status')!r} is not one of {METRIC_STATUSES}")
    if metric.get("value") is not None and not isinstance(metric.get("value"), (int, float)):
        problems.append(f"{name}.value is not a number or null")
    if metric.get("status") == "pending" and metric.get("value") is not None:
        problems.append(f"{name} is pending but has a value")
    if secondary:
        problems += [f"{name}.{key} is missing" for key in ("operator", "limit", "meets_limit") if key not in metric]
        if metric.get("meets_limit") not in (True, False, None):
            problems.append(f"{name}.meets_limit is not true, false or null")
    return problems


def row_problems(row: dict, parsed: dict) -> list[str]:
    problems = []
    for column in JSON_COLUMNS:
        if row[column] != compact_json(json.loads(row[column])):
            problems.append(f"{column} is not compact single-line JSON")
    for item in parsed["decision_metrics_json"]:
        where = f"metrics of {item.get('ad_variant_id')}"
        if not isinstance(item.get("scope"), dict) or "scope_id" not in item.get("scope", {}):
            problems.append(f"{where}: scope.scope_id is missing")
        problems += [f"{where}: {p}" for p in _metric(item.get("primary"), "primary", False)]
        problems += [f"{where}: {p}" for p in _metric(item.get("secondary"), "secondary", True)]
    for item in parsed["creative_recommendations_json"]:
        for key in ("ad_variant_id", "element", "proposed_change"):
            if key not in item:
                problems.append(f"creative recommendation without {key}")
    for item in parsed["comparisons_json"]:
        status = item.get("status")
        if status not in ("analyzed", "proposed"):
            problems.append(f"comparison status {status!r} is not analyzed or proposed")
        for key in ("arms", "varied", "held_fixed"):
            if not isinstance(item.get(key), list) or not all(isinstance(x, str) for x in item.get(key, [])):
                problems.append(f"comparison {key} is not a list of strings")
        if status == "analyzed" and (not item.get("comparison_id") or not item.get("finding")):
            problems.append("analyzed comparison without comparison_id or finding")
        if status == "proposed" and (item.get("comparison_id") is not None or not item.get("decision_rule")):
            problems.append("proposed comparison needs a null comparison_id and a decision_rule")
        if "estimated_cost_usd" in item and "available_for_test_usd" in item and "fits_budget" in item:
            fits = item["estimated_cost_usd"] <= item["available_for_test_usd"]
            if item["fits_budget"] != fits:
                problems.append(f"fits_budget={item['fits_budget']} contradicts cost {item['estimated_cost_usd']} "
                                f"against {item['available_for_test_usd']} available")
        if "available_for_test_usd" in item and float(item["available_for_test_usd"]) != float(row["unallocated_budget_usd"]):
            problems.append("available_for_test_usd differs from the unallocated budget (R7)")
    for ref in parsed["evidence_refs_json"]:
        if not ref.get("source_id") or "detail" not in ref:
            problems.append("evidence reference without source_id or detail")
    if not row["rationale"].strip():
        problems.append("the rationale is empty")
    return problems
