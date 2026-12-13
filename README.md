# Campaign Budget Agent

A Python agent that allocates ad budgets under spending caps, return limits and incomplete evidence. It can leave money unspent and show which constraint ruled out each placement.

[Try the demo](#try-the-demo) · [Run on the challenge dataset](docs/running.md) · [Evaluation](docs/evaluation.md) · [Decision engine](code/agent/engine/plan.py)

## Would you spend the last $15?

A shop has **$120** and wants the lowest cost per kept order. Returns must stay at or below **8%**. The cheapest placement has a 12% return rate, so the agent skips it. The two eligible placements can take only $105.

| Placement | Cost per kept order | Return rate | Spend cap | Allocation |
|---|---:|---:|---:|---:|
| Feed | $3.00 | 12% | $120 | $0 |
| Stories | $4.00 | 8% | $75 | $75 |
| Search | $5.00 | 4% | $30 | $30 |

**$105 allocated · $15 held back.** Raise the limit to 12% and Feed qualifies. The same engine now allocates the entire $120 to Feed.

## Try the demo

The fictional shop runs through the actual planner. [uv](https://docs.astral.sh/uv/) installs the locked Python 3.12 environment on first use. No API key or challenge dataset is required.

```bash
uv run --frozen --project code python code/demo.py
uv run --frozen --project code python code/demo.py --max-returns 12
```

## Where the decisions happen

| Stage | Responsibility |
|---|---|
| [Evidence](code/agent/data/loader.py) | Read SQLite records as of the decision date. Keep scheduled limits separate from active caps. |
| [Text](code/agent/compiler/compile.py) and [media](code/agent/gate/creative.py) | Extract constraints from source quotes and inspect the approved crop or the video segment that actually ran. These optional steps use models. |
| [Allocation](code/agent/engine/plan.py) | Compare rates before rounding, account for shared caps and fixed bookings, then price tests against the balance. |
| [Explanation](code/agent/writer/write.py) | Describe the computed plan. The writer cannot change the amounts. |
| [Evaluation](code/evaluator/) | Recompute metrics from the original records and flag unsupported spending or unexplained holds. |

## How it was tested

The original model-assisted run matched **37 of 37** published example allocations. On 500 separate requests across 30 campaigns, the local evaluator passed 496 and flagged four for human review. For instance, an image alone could not establish signed permission to run an ad.

The [evaluation notes](docs/evaluation.md) explain what the checks can establish and where the model reviews disagreed. The [test suite](code/tests/) includes cases with delayed reports, overlapping evidence, failed model calls and invalid budget changes.

Built independently using the [HackerRank Orchestrate December 2026](https://github.com/interviewstreet/hackerrank-orchestrate-december26/tree/44cc3a7d4938176de59dc28420d9ce95839f380a) dataset. All results above are local measurements.
