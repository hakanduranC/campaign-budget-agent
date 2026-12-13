# Evaluation

[Project overview](../README.md) · [Run the pipeline](running.md) · [Evaluator tests](../code/tests/test_phase7_evaluator.py)

These measurements come from the original model-assisted run. The project used the [December 2026 challenge inputs](https://github.com/interviewstreet/hackerrank-orchestrate-december26/tree/44cc3a7d4938176de59dc28420d9ce95839f380a). It was never submitted for judging and has no official score.

## What was measured

| Check | Local result |
|---|---|
| Published worked examples | 37 of 37 allocation plans and 1,356 of 1,356 checked metric and test-budget fields matched |
| 500 requests across 30 campaigns | 496 passed local checks, 4 flagged for human review, 0 failed |
| Offline replay using the original model cache | Identical output CSV and all 500 case traces |
| Comparison with a second solver | Same allocations and unspent balances for 500 of 500 requests |

The evaluator reads the raw tables separately from the planning engine. It recomputes metrics and checks each allocation against the budget, placement eligibility and effective limits. It also flags money left idle without an explanation in the decision trace.

## Where judgment is still required

The four reviews involved creative requirements the media could not establish, such as signed placement clearance. A human should verify those conditions before acting.

## Cross-checks and limitations

The 500 requests have no published answer key. The first comparison with the second solver found eight disagreements. A ninth surfaced during revisions. For example, one check searched only the image for a theme stated in the ad copy. The fix evaluates copy, button text and media together. The final agreement on those nine cases reflects that feedback and cannot be treated as independent validation.

The second solver checked the money allocated to each placement and the unspent balance. It did not grade the written recommendations. A separate visual review examined 121 checks where the first model rejected the creative as delivered. The second model agreed on 89, disagreed on 9 and gave no opinion on 23. Those discrepancies remain open and are separate from the four evaluator flags.
