"""Accuracy against the 37 official worked answers (dataset/sample_output.csv).

This is the only ground truth the dataset gives. It is used as a regression measure for the
agent, never as a source of rules: the agent's code does not read the sample answers.
"""

import csv
import json
from pathlib import Path


def _plan(row: dict) -> tuple:
    allocations = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
                         for a in json.loads(row["allocations_json"]))
    return allocations, float(row["unallocated_budget_usd"])


def compare(official_csv: Path, ours_csv: Path) -> dict:
    with official_csv.open(encoding="utf-8", newline="") as handle:
        official = {r["case_id"]: r for r in csv.DictReader(handle)}
    with ours_csv.open(encoding="utf-8", newline="") as handle:
        ours = {r["case_id"]: r for r in csv.DictReader(handle)}
    result = {"cases": len(official), "plan_matches": 0, "plan_differences": [], "metric_fields": 0, "metric_matches": 0,
              "comparison_shape": [0, 0], "recommendation_presence": [0, 0]}
    for case_id, want in official.items():
        got = ours.get(case_id)
        if got is None:
            result["plan_differences"].append(f"{case_id}: no row")
            continue
        if _plan(got) == _plan(want):
            result["plan_matches"] += 1
        else:
            result["plan_differences"].append(f"{case_id}: got {_plan(got)} want {_plan(want)}")
        mine = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(got["decision_metrics_json"])}
        for m in json.loads(want["decision_metrics_json"]):
            other = mine.get((m["ad_variant_id"], m["scope"]["scope_id"]), {})
            for part, keys in (("primary", ("value", "status")), ("secondary", ("value", "status", "meets_limit"))):
                for key in keys:
                    result["metric_fields"] += 1
                    result["metric_matches"] += other.get(part, {}).get(key, "missing") == m[part].get(key)
        want_comparisons = sorted((c["status"], c.get("comparison_id")) for c in json.loads(want["comparisons_json"]))
        got_comparisons = sorted((c["status"], c.get("comparison_id")) for c in json.loads(got["comparisons_json"]))
        result["comparison_shape"][1] += 1
        result["comparison_shape"][0] += want_comparisons == got_comparisons
        result["recommendation_presence"][1] += 1
        result["recommendation_presence"][0] += (bool(json.loads(want["creative_recommendations_json"]))
                                                 == bool(json.loads(got["creative_recommendations_json"])))
        for want_c, got_c in zip(sorted(json.loads(want["comparisons_json"]), key=lambda c: c["status"]),
                                 sorted(json.loads(got["comparisons_json"]), key=lambda c: c["status"]), strict=False):
            for key in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
                if key in want_c:
                    result["metric_fields"] += 1
                    result["metric_matches"] += got_c.get(key, "missing") == want_c[key]
    return result
