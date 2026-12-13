# Campaign Budget Agent

Which ads should get the next $120? The cheapest ad can lose money if too many customers return their orders. This Python agent checks the evidence for each placement, splits a budget under spending and quality limits, and explains how much money to hold back.

Built for the [December 2026 HackerRank Orchestrate challenge](https://github.com/interviewstreet/hackerrank-orchestrate-december26/tree/44cc3a7d4938176de59dc28420d9ce95839f380a). This is an independent portfolio project. It was never submitted or officially scored.

## Try a decision

The demo uses the real [allocation engine](code/agent/engine/plan.py) with a fictional shop. It needs [uv](https://docs.astral.sh/uv/) and Python 3.12. The first run installs the locked dependencies. The demo uses no external dataset, API keys or model calls.

```bash
uv run --frozen --project code python code/demo.py
uv run --frozen --project code python code/demo.py --max-returns 12
```

| Placement | Cost per kept order | Returns | Spend cap | At an 8% limit | At a 12% limit |
|---|---:|---:|---:|---:|---:|
| Feed | $3.00 | 12% | $120 | $0 | $120 |
| Stories | $4.00 | 8% | $75 | $75 | $0 |
| Search | $5.00 | 4% | $30 | $30 | $0 |
| **Left unallocated** | | | | **$15** | **$0** |

At 8%, Stories qualifies exactly at the limit. Stories and Search can take only $105 between them. At 12%, Feed qualifies and can absorb the entire budget at the lowest cost per kept order.

## How the agent works

```mermaid
flowchart LR
    A[CSV and SQLite] --> B[Evidence at decision date]
    B --> C[Quoted constraints]
    D[Images and video] --> E[Creative checks]
    C --> F[Python allocation engine]
    E --> F
    B --> F
    F --> G[Plan and explanation]
    A --> H[Independent evaluator]
    G --> H
```

1. **Reconstruct the decision date.** The [loader](code/agent/data/loader.py) keeps reports at their original granularity and hides results published after the cutoff. It separates a future change to a cap from the cap in force today.
2. **Read the exceptions.** In model-assisted mode, the [compiler](code/agent/compiler/compile.py) extracts constraints from text. Code checks quotes, identifiers and amounts against their sources. The [creative check](code/agent/gate/creative.py) looks at the approved crop or the part of the video that actually ran.
3. **Allocate the money.** Python compares rates before rounding, accounts for shared limits and fixed bookings, and calculates test costs from the remaining balance. The [writer](code/agent/writer/write.py) receives the calculated decision. Its response cannot change the allocation.
4. **Check the decision again.** A separate [evaluator](code/evaluator/) reads the raw data directly. It checks eligibility, budget arithmetic, citations, reported metrics and unexplained differences from a structured baseline. Import rules keep it independent of the agent.

## Evidence from the original run

| Check | Local result |
|---|---|
| Published worked examples | 37 of 37 allocation plans and 1,356 of 1,356 checked metric and test-budget fields matched |
| 500 requests across 30 campaigns | 496 passed local checks, 4 flagged for human review, 0 failed |
| Offline replay using the original model cache | Identical output CSV and all 500 case traces |
| Comparison with a second solver | Same allocations and unspent balances for 500 of 500 requests |

The four reviews involved creative requirements the media could not establish, such as signed placement clearance. A human should verify those conditions before acting.

The 500 requests have no published answer key. The first comparison with the second solver found eight disagreements. A ninth surfaced during revisions. For example, one check searched only the image for a theme stated in the ad copy. The fix evaluates copy, button text and media together. The final agreement on those nine cases reflects that feedback and cannot be treated as independent validation.

The second solver checked the money allocated to each placement and the unspent balance. It did not grade the written recommendations. A separate visual review examined 121 checks where the first model rejected the creative as delivered. The second model agreed on 89, disagreed on 9 and gave no opinion on 23. Those discrepancies remain open and are separate from the four evaluator flags.

## Run the challenge locally

Use Git and FFmpeg (including `ffprobe`) for the full test suite. The fetch script downloads the original public inputs at a pinned Git revision and leaves an existing dataset untouched.

```bash
python3 code/tools/fetch_dataset.py
uv run --frozen --project code python code/main.py
uv run --frozen --project code python code/evaluation/main.py
uv run --frozen --project code python code/explore.py case_10 --sample
```

These commands run the **structured baseline** with no paid calls. It reads the tables, uses a template explanation and skips text and media interpretation. It writes `output.csv`, per-case traces in `code/traces/scored/` and a local report in `code/evaluation/evaluation.md`. The baseline can miss requirements in free text and images.

<details>
<summary>Optional model-assisted run and reproducibility limits</summary>

Copy `.env.example` to `.env` and supply your own Anthropic API key. The next command sends request data and media to the provider and can incur charges. Start with one case.

```bash
uv run --frozen --project code python code/main.py --llm-backend anthropic --effort medium --limit 1 --output trial.csv --trace-dir .cache/trial
```

For all requests, remove `--limit 1 --output trial.csv --trace-dir .cache/trial` and run the evaluator again. Check model availability and pricing first. The spend guard uses estimated costs. The usage report aggregates calls across the checkout, including development and retries.

The original full run used Claude for text and image interpretation, Gemini for video transcripts, and Astra as a second solver. The optional `code/tools/transcribe.py` uses the authenticated `agy` CLI and sends audio to that service. Without transcripts, speech evidence is unavailable. The evaluator skips the optional second-solver check when its answer file is absent.

The repository excludes model caches, generated plans, transcripts, second-solver answers and development logs. A fresh run can produce different model responses. The local results above describe the original run.

</details>

## Tests

```bash
cd code
uv run --frozen pytest -q
uv run --frozen ruff check .
uv run --frozen lint-imports
uv run --frozen python tools/lint_hardcode.py
```

The [demo tests](code/tests/test_demo.py) can run before fetching any inputs. The full suite also exercises cutoff dates, pending reports, duplicate evidence, invalid A/B groups, creative checks, model failures and attempts to change a computed budget.
