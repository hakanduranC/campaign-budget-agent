"""Writes evaluation/evaluation.md: the summary, the two ledgers and one verdict per case."""

from collections import Counter
from pathlib import Path

from evaluator.invariants import Verdict

HOW_TO_READ = """## How to read this report

The evaluator is independent code: it reads the raw dataset with its own queries and never imports the agent.
It can prove that a plan breaks a rule; it cannot prove that a plan is the official answer, because the
500 scored requests have no published answers.

- **FAIL**: a hard rule is broken (budget does not reconcile, ineligible scope, spend above a limit or cap in
  effect, a citation that does not exist or was reported after the cutoff, a malformed cell).
- **REVIEW**: nothing is provably wrong, but a person should look: a reported number differs from the raw
  report without a declared reason, money sits on a placement the structured columns do not support (US),
  money was held back although the structured plan would spend it and the trace gives no reason (UA), the
  blind second solver funded different placements, or the agent itself marked the case (a model stage
  failed, or a creative detail could not be verified from the media).
- **PASS**: every invariant holds, every difference from the structured plan is explained by a text fact
  or a creative check named in the trace. When a second-solver plan is available, the allocation also
  matches that plan."""


def write_report(verdicts: list[Verdict], path: Path, output_csv: Path, file_problems: list[str],
                 ledgers: dict[str, dict], samples: dict | None, second: dict | None = None) -> None:
    counts = Counter(v.verdict for v in verdicts)
    us = sum(float(x["us_usd"]) for x in ledgers.values())
    ua = sum(float(x["ua_usd"]) for x in ledgers.values())
    text_cases = sum(1 for x in ledgers.values() if x["explained_by_text"])
    lines = ["# Evaluation report", "",
             f"- Output file checked: `{output_csv.name}`",
             (f"- Cases: {len(verdicts)}  |  PASS: {counts.get('PASS', 0)}  |  REVIEW: "
              f"{counts.get('REVIEW', 0)}  |  FAIL: {counts.get('FAIL', 0)}"),
             f"- File-level problems: {'; '.join(file_problems) if file_problems else 'none'}",
             f"- Unsupported spending ledger (US): ${us:,.2f} in {sum(1 for x in ledgers.values() if x['us_usd'])} cases",
             f"- Unnecessary abstention ledger (UA): ${ua:,.2f} in {sum(1 for x in ledgers.values() if x['ua_usd'])} cases",
             f"- Cases where the plan differs from the structured-only plan for a declared text reason: {text_cases}",
             ""]
    if samples:
        fields = f"{samples['metric_matches']} of {samples['metric_fields']}"
        lines += ["## Accuracy on the official worked samples", "",
                  "The supplied sample run was compared with `dataset/sample_output.csv`.", "",
                  f"- Allocation and unallocated amount equal: {samples['plan_matches']} of {samples['cases']}",
                  f"- Metric and test-budget fields equal (value, status, meets_limit, cost, balance, fits): {fields}",
                  (f"- Same set of comparisons (status and comparison id): {samples['comparison_shape'][0]} of "
                   f"{samples['comparison_shape'][1]}"),
                  (f"- Creative recommendation present exactly when the sample has one: "
                   f"{samples['recommendation_presence'][0]} of {samples['recommendation_presence'][1]}"),
                  *[f"- difference: {d}" for d in samples["plan_differences"]], ""]
    if second:
        lines += ["## Comparison with a blind second solver", "",
                  f"- Same funded placements and unallocated amount: {second['equal']} of {second['compared']} cases",
                  f"- Solver: {second['provenance']['solver']}",
                  f"- Method: {second['provenance']['method']}",
                  f"- Caution: {second['provenance']['caution']}", ""]
    lines += [HOW_TO_READ, "", "## Cases", "", "| case_id | verdict | checks run | reason |", "|---|---|---|---|"]
    for v in verdicts:
        reason = "; ".join(v.failed or v.review or v.notes) or "all checks hold"
        lines.append(f"| {v.case_id} | {v.verdict} | {', '.join(v.checked)} | {reason.replace('|', '/')} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
