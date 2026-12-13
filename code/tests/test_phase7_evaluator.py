"""Independent evaluator: contract shape, recomputation, and the two ledgers, with seeded faults."""

import copy
import json

from agent.engine.plan import decide
from agent.output.render import output_row
from contracts.output import OUTPUT_HEADER
from evaluator.contract import file_problems, row_problems
from evaluator.invariants import current_limit
from evaluator.raw import RawData
from evaluator.recompute import lines_for, structured_plan
from runtime import paths
from tests.test_phase1_data import _checked
from tests.test_phase2_engine import spec_with


def plain_row(pack_of, rules, case_id):
    pack = pack_of(case_id)
    return output_row(pack, decide(pack, spec_with(), rules))


def test_a_valid_plan_passes_every_check(pack_of, rules):
    verdict = _checked("case_62", plain_row(pack_of, rules, "case_62"))
    assert verdict.verdict == "PASS", (verdict.failed, verdict.review)
    assert {"metrics_recomputed", "unsupported_spending", "unnecessary_abstention"} <= set(verdict.checked)


def test_a_changed_metric_is_flagged(pack_of, rules):
    row = plain_row(pack_of, rules, "case_62")
    row["decision_metrics_json"][0]["qualifying_outcomes"] += 5
    verdict = _checked("case_62", row)
    assert verdict.verdict == "REVIEW" and any("outcomes" in r and "vs raw" in r for r in verdict.review)


def test_holding_money_back_without_a_reason_goes_to_the_abstention_ledger(pack_of, rules):
    row = plain_row(pack_of, rules, "case_62")
    budget = sum(a["allocation_usd"] for a in row["allocations_json"]) + row["unallocated_budget_usd"]
    row["allocations_json"], row["unallocated_budget_usd"] = [], budget
    verdict = _checked("case_62", row)
    assert verdict.verdict == "REVIEW" and any(r.startswith("UA:") for r in verdict.review)


def test_spend_on_a_failing_ad_goes_to_the_unsupported_ledger(pack_of, rules, scored):
    for case_id in scored:  # the first scored case that has an ad failing its secondary limit
        row = plain_row(pack_of, rules, case_id)
        failing = next((m for m in row["decision_metrics_json"] if m["secondary"]["meets_limit"] is False), None)
        if failing:
            break
    budget = sum(a["allocation_usd"] for a in row["allocations_json"]) + row["unallocated_budget_usd"]
    row["allocations_json"] = [{"ad_variant_id": failing["ad_variant_id"], "scope": failing["scope"], "allocation_usd": 1}]
    row["unallocated_budget_usd"] = budget - 1
    verdict = _checked(case_id, row)
    assert any(r.startswith("US:") and "secondary limit fails" in r for r in verdict.review)


def test_contract_shape_faults_are_failures(pack_of, rules):
    row = plain_row(pack_of, rules, "case_62")
    bad = copy.deepcopy(row)
    bad["decision_metrics_json"][0]["primary"]["status"] = "done"
    bad["comparisons_json"] = [{"status": "proposed", "comparison_id": None, "arms": ["a", "b"], "varied": ["x"],
                                "held_fixed": ["y"], "decision_rule": "switch if cheaper",
                                "estimated_cost_usd": bad["unallocated_budget_usd"] + 1,
                                "available_for_test_usd": bad["unallocated_budget_usd"], "fits_budget": True}]
    failed = _checked("case_62", bad).failed
    assert any("status 'done'" in f for f in failed) and any("fits_budget=True contradicts" in f for f in failed)
    pretty = {k: (json.dumps(v, indent=1) if k.endswith("_json") else str(v)) for k, v in row.items()}
    parsed = {k: v for k, v in row.items() if k.endswith("_json")}
    assert any("compact" in p for p in row_problems(pretty, parsed))


def test_file_level_checks(tmp_path):
    good = tmp_path / "good.csv"
    good.write_bytes(b"case_id\nx\n")
    assert file_problems(good, OUTPUT_HEADER, ["case_1", "case_2"], {"case_1", "case_2"}) == []
    crlf = tmp_path / "crlf.csv"
    crlf.write_bytes(b"case_id\r\nx\r\n")
    problems = file_problems(crlf, OUTPUT_HEADER[:-1], ["case_1", "case_1", "case_9"], {"case_1", "case_2"})
    assert len(problems) == 5  # CRLF, header, duplicate, unknown id, missing row


def test_the_evaluators_own_plan_agrees_with_the_agent_on_structured_cases(repo, scored, rules, pack_of):
    """Two independent implementations (agent engine, evaluator) must give the same structured-only plan."""
    raw = RawData(paths.DATASET_DIR)
    import csv
    with (paths.DATASET_DIR / "marketing_requests.csv").open(encoding="utf-8", newline="") as handle:
        requests = list(csv.DictReader(handle))[:120]
    different = []
    for request in requests:
        pack = pack_of(request["case_id"])
        mine = {(a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"])
                for a in decide(pack, spec_with(), rules).allocations}
        theirs = {k: float(v) for k, v in structured_plan(raw, request, lines_for(raw, request), current_limit).items()}
        if mine != theirs:
            different.append(request["case_id"])
    assert len(different) <= 2, different  # the evaluator reads "dashboard" definitions itself (IKEA cases)


def test_second_solver_difference_is_reported_and_equal_plans_are_not():
    from evaluator.second_solver import difference
    answer = {"allocations": [["ad_1", "scope_1", 60], ["ad_2", "scope_2", 40]], "unallocated": 20, "confidence": "high"}
    same = [{"ad_variant_id": "ad_2", "scope": {"scope_id": "scope_2"}, "allocation_usd": 40},
            {"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 30},
            {"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 30}]  # split rows count once
    assert difference(same, 20, answer) is None
    other = difference(same[:1], 80, answer)
    assert "second solver: $60 on ad_1 in scope_1" in other and "agent: $40 on ad_2 in scope_2" in other
    assert "nothing funded" in difference([], 120, answer)
