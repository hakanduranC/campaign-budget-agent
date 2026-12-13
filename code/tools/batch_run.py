"""Full run at half price: answer the model stages through the Message Batches API, then write output.csv.

    uv run --project code python code/tools/batch_run.py                      # all 500 requests
    uv run --project code python code/tools/batch_run.py --cases case_638 case_639

How it works: the pipeline is run once per model stage with a client that replays cached answers and
sets the missing requests of that stage aside (media cards, compile, creative gate, writer). Each set is
sent as one batch and its answers are stored in the replay cache. The last, normal run then finds
every answer in the cache; a request whose batch answer was invalid is retried online there.
Batches usually finish within an hour. If this script is interrupted while waiting, run it again:
it picks up the saved batch instead of paying twice.
"""

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.pipeline import ALL_STAGES, Settings, run
from agent.rules import load_candidates, load_rulebook
from runtime import paths
from runtime.llm import DeferringClient, default_ledger, make_client
from runtime.usage import BudgetExceeded

# (request stage to send as a batch, pipeline stages to run while collecting it)
PASSES = [("media_card", ("media",)), ("compile", ("compile",)), ("creative_gate", ("compile", "gate")),
          ("writer", ALL_STAGES)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch run of the campaign budget agent")
    parser.add_argument("--requests", type=Path, default=paths.DATASET_DIR / "marketing_requests.csv")
    parser.add_argument("--dataset", type=Path, default=paths.DATASET_DIR)
    parser.add_argument("--output", type=Path, default=paths.OUTPUT_CSV)
    parser.add_argument("--trace-dir", type=Path, default=paths.TRACE_DIR)
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="claude-sonnet-5-5")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--passes", default=",".join(stage for stage, _ in PASSES),
                        help="batch passes to run, in order; with fewer passes no output.csv is written")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    rules = load_rulebook(paths.RULEBOOK_PATH)
    load_candidates(paths.CANDIDATES_PATH)
    ledger = default_ledger()
    print(f"API spend before this run: {ledger.prior_usd:.2f} USD (ceiling {ledger.max_api_usd} USD)")
    cached = make_client("anthropic", ledger)
    only = set(args.cases) if args.cases else None

    def settings(client, stages) -> Settings:
        return Settings(client=client, compile_model=args.model, gate_model=args.model, writer_model=args.model,
                        effort=args.effort, stages=stages)

    with tempfile.TemporaryDirectory() as tmp:
        wanted = args.passes.split(",")
        unknown = sorted(set(wanted) - {stage for stage, _ in PASSES})
        if unknown or len(set(wanted)) != len(wanted):
            sys.exit(f"--passes must name each of {[stage for stage, _ in PASSES]} at most once; got {wanted}")
        for stage, stages in PASSES:
            if stage not in wanted:
                continue
            deferring = DeferringClient(cached, stage)
            run(args.requests, args.dataset, Path(tmp) / "provisional.csv", Path(tmp) / "traces", rules, args.limit,
                workers=args.workers, only=only, settings=settings(deferring, stages))
            try:
                stored, missing = cached.prefill(list(deferring.pending.values()))
            except BudgetExceeded as stop:
                sys.exit(f"stage {stage}: {stop}. Nothing was sent; raise MAX_API_USD in .env or run fewer cases.")
            print(f"stage {stage}: {len(deferring.pending)} requests sent to the batch, {stored} answers stored, "
                  f"{missing} left for the online retry; spend this run {ledger.billed_usd:.2f} USD", flush=True)
    if len(wanted) < len(PASSES):
        print(f"passes done: {wanted}; run again without --passes to finish and write the output")
        return
    rows = run(args.requests, args.dataset, args.output, args.trace_dir, rules, args.limit, workers=args.workers,
               only=only, settings=settings(cached, ALL_STAGES))
    funded = sum(1 for r in rows if r["allocations_json"])
    print(f"wrote {len(rows)} rows to {args.output} ({funded} with spend, {len(rows) - funded} without)")
    for (backend, model), total in sorted(ledger.totals_by_model().items()):
        print(f"calls this run: {backend} {model}: {total['calls']}, in {total['input_tokens']} out "
              f"{total['output_tokens']} tokens, {total['cost_usd']:.4f} USD")
    print(f"API spend: this run {ledger.billed_usd:.2f} USD, all runs {ledger.prior_usd + ledger.billed_usd:.2f} USD")


if __name__ == "__main__":
    main()
