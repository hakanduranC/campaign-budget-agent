# Running the pipeline

[Project overview](../README.md) · [Evaluation](evaluation.md)

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/) and Python 3.12.

## Structured baseline

Use Git and FFmpeg (including `ffprobe`) for the full test suite. The fetch script downloads the original public inputs at a pinned Git revision and leaves an existing dataset untouched.

```bash
python3 code/tools/fetch_dataset.py
uv run --frozen --project code python code/main.py
uv run --frozen --project code python code/evaluation/main.py
uv run --frozen --project code python code/explore.py case_10 --sample
```

The baseline makes no model calls. It reads the structured fields and uses a template explanation. It writes `output.csv`, per-case traces in `code/traces/scored/` and a local report in `code/evaluation/evaluation.md`. The baseline can miss requirements in free text and images.

## Optional model-assisted run

Copy `.env.example` to `.env` and supply your own Anthropic API key. The next command sends request data and media to the provider and can incur charges. Start with one case.

```bash
uv run --frozen --project code python code/main.py --llm-backend anthropic --effort medium --limit 1 --output trial.csv --trace-dir .cache/trial
```

For all requests, remove `--limit 1 --output trial.csv --trace-dir .cache/trial` and run the evaluator again. Check model availability and pricing first. The spend guard uses estimated costs. The usage report aggregates calls across the checkout, including development and retries.

## Reproducibility

The original full run used Claude for text and image interpretation, Gemini for video transcripts, and Astra as a second solver. The optional `code/tools/transcribe.py` uses the authenticated `agy` CLI and sends audio to that service. Without transcripts, speech evidence is unavailable. The evaluator skips the optional second-solver check when its answer file is absent.

The repository excludes model caches, generated plans, transcripts, second-solver answers and development logs. A fresh run can produce different model responses. The [recorded measurements](evaluation.md) describe the original run.

## Tests

```bash
cd code
uv run --frozen pytest -q
uv run --frozen ruff check .
uv run --frozen lint-imports
uv run --frozen python tools/lint_hardcode.py
```

The [demo tests](../code/tests/test_demo.py) can run before fetching any inputs. The full suite also exercises cutoff dates, pending reports, duplicate evidence, invalid A/B groups, creative checks, model failures and attempts to change a computed budget.
