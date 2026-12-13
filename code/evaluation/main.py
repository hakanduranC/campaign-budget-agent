"""Evaluator entry point: checks output.csv against the raw dataset and writes evaluation.md.

    uv run --project code python code/evaluation/main.py
    uv run --project code python code/evaluation/main.py --samples-output path/to/agent_output_for_samples.csv

Exit code 1 when a file-level problem or a FAIL is found.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make code/ importable

from evaluator.contract import file_problems as contract_file_problems
from evaluator.contract import row_problems
from evaluator.invariants import check_case
from evaluator.ledgers import check_claims, load_trace
from evaluator.raw import RawData, requests_by_case
from evaluator.report import write_report
from evaluator.samples import compare
from evaluator.second_solver import difference, load
from runtime import paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent evaluator")
    parser.add_argument("--requests", type=Path, default=paths.DATASET_DIR / "marketing_requests.csv")
    parser.add_argument("--dataset", type=Path, default=paths.DATASET_DIR)
    parser.add_argument("--output", type=Path, default=paths.OUTPUT_CSV)
    parser.add_argument("--trace-dir", type=Path, default=paths.TRACE_DIR, help="agent traces, read as data")
    parser.add_argument("--report", type=Path, default=paths.EVALUATION_DIR / "evaluation.md")
    parser.add_argument("--second-solver", type=Path, default=paths.EVALUATION_DIR / "second_solver_astra.json",
                        help="answers of an independent blind solver; skipped when the file does not exist")
    parser.add_argument("--samples-output", type=Path, default=None,
                        help="the agent's output for dataset/sample_marketing_requests.csv, compared with the official answers")
    args = parser.parse_args()

    requests = requests_by_case(args.requests)
    with args.output.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        all_rows = list(reader)
    rows = {row["case_id"]: row for row in all_rows}
    problems = contract_file_problems(args.output, header, [r["case_id"] for r in all_rows], set(requests))
    raw = RawData(args.dataset)
    second = load(args.second_solver)
    second_stats = {"compared": 0, "equal": 0} if second else None
    verdicts, ledgers = [], {}
    for case_id, request in requests.items():
        verdict = check_case(request, rows.get(case_id), raw)
        if verdict.parsed is not None:
            verdict.failed += row_problems(rows[case_id], verdict.parsed)
            verdict.checked.append("contract_shape")
            ledgers[case_id] = check_claims(request, rows[case_id], verdict.parsed, raw,
                                            load_trace(args.trace_dir, case_id), verdict)
            answer = second["answers"].get(case_id) if second else None
            if answer is not None:
                second_stats["compared"] += 1
                problem = difference(verdict.parsed["allocations_json"], rows[case_id]["unallocated_budget_usd"], answer)
                if problem:
                    verdict.review.append(problem)
                else:
                    second_stats["equal"] += 1
                verdict.checked.append("second_solver")
        verdicts.append(verdict)
    samples = None
    if args.samples_output:
        samples = compare(args.dataset / "sample_output.csv", args.samples_output)
    write_report(verdicts, args.report, args.output, problems, ledgers, samples,
                 {**second_stats, "provenance": second["provenance"]} if second else None)
    failed = [v for v in verdicts if v.failed]
    review = [v for v in verdicts if not v.failed and v.review]
    print(f"{len(verdicts)} cases checked: {len(verdicts) - len(failed) - len(review)} PASS, "
          f"{len(review)} REVIEW, {len(failed)} FAIL")
    print(f"US ledger ${sum(float(x['us_usd']) for x in ledgers.values()):,.2f}  |  "
          f"UA ledger ${sum(float(x['ua_usd']) for x in ledgers.values()):,.2f}")
    if second_stats:
        print(f"blind second solver: same plan in {second_stats['equal']} of {second_stats['compared']} cases")
    if samples:
        print(f"official samples: plan equal in {samples['plan_matches']} of {samples['cases']}, "
              f"fields equal {samples['metric_matches']} of {samples['metric_fields']}")
    for problem in problems:
        print(f"FILE PROBLEM: {problem}")
    for v in failed[:10]:
        print(f"  {v.case_id}: {'; '.join(v.failed)}")
    print(f"report: {args.report}")
    if problems or failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
