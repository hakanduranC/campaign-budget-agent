"""Agent entry point: reads dataset/marketing_requests.csv and writes output.csv at the repo root.

Run from the repository root:
    uv run --project code python code/main.py
`python3 code/main.py` also works: if the dependencies are missing it restarts itself under uv.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

try:
    import pydantic  # noqa: F401
    import yaml  # noqa: F401
except ModuleNotFoundError:  # plain interpreter without the project environment
    uv = shutil.which("uv")
    if uv is None or os.environ.get("CAMPAIGN_AGENT_REEXEC"):
        sys.exit("Dependencies are missing. Install uv, then run: uv run --project code python code/main.py")
    os.environ["CAMPAIGN_AGENT_REEXEC"] = "1"
    os.execv(uv, [uv, "run", "--project", str(Path(__file__).resolve().parent), "python", *sys.argv])

from agent.pipeline import ALL_STAGES, Settings, run
from agent.rules import load_candidates, load_rulebook
from runtime import paths
from runtime.llm import default_ledger, make_client


def main() -> None:
    parser = argparse.ArgumentParser(description="Campaign budget agent")
    parser.add_argument("--requests", type=Path, default=paths.DATASET_DIR / "marketing_requests.csv")
    parser.add_argument("--dataset", type=Path, default=paths.DATASET_DIR)
    parser.add_argument("--output", type=Path, default=paths.OUTPUT_CSV)
    parser.add_argument("--trace-dir", type=Path, default=paths.TRACE_DIR)
    parser.add_argument("--limit", type=int, default=None, help="only the first N requests")
    parser.add_argument("--cases", nargs="*", default=None, help="only these case ids")
    parser.add_argument("--llm-backend", "--compile-backend", dest="backend",
                        choices=["none", "claude_agent_sdk", "anthropic"], default="none",
                        help="model backend; 'none' uses structured columns only and a template rationale")
    parser.add_argument("--gate-backend", choices=["claude_agent_sdk", "anthropic"], default=None,
                        help="backend for the vision gate, when it differs from --llm-backend")
    parser.add_argument("--model", default="claude-sonnet-5-5", help="model for the text compiler")
    parser.add_argument("--gate-model", default="claude-sonnet-5-5")
    parser.add_argument("--writer-model", default="claude-sonnet-5-5")
    parser.add_argument("--effort", default="medium", help="output_config.effort for API calls (low, medium, high)")
    parser.add_argument("--stages", default=",".join(ALL_STAGES), help="model stages to run: media,compile,gate,writer")
    parser.add_argument("--cache-dir", type=Path, default=None, help="replay cache folder (default .cache/llm)")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    rules = load_rulebook(paths.RULEBOOK_PATH)
    load_candidates(paths.CANDIDATES_PATH)  # fails if a candidate policy is marked approved
    ledger = default_ledger()
    client = None if args.backend == "none" else make_client(args.backend, ledger, args.cache_dir)
    gate_client = make_client(args.gate_backend, ledger, args.cache_dir) if args.gate_backend else None
    settings = Settings(client=client, gate_client=gate_client, compile_model=args.model, gate_model=args.gate_model,
                        writer_model=args.writer_model, effort=args.effort,
                        stages=tuple(s for s in args.stages.split(",") if s))
    rows = run(args.requests, args.dataset, args.output, args.trace_dir, rules, args.limit, workers=args.workers,
               only=set(args.cases) if args.cases else None, settings=settings)
    funded = sum(1 for r in rows if r["allocations_json"])
    print(f"wrote {len(rows)} rows to {args.output} ({funded} with spend, {len(rows) - funded} without)")
    print(f"traces: {args.trace_dir}")
    if client is not None:
        for (backend, model), total in sorted(ledger.totals_by_model().items()):
            print(f"model calls this run (cache hits not counted): {backend} {model}: {total['calls']} calls, "
                  f"in {total['input_tokens']} out {total['output_tokens']} tokens, {total['cost_usd']:.4f} USD")
        print(f"API spend this run: {ledger.billed_usd:.4f} USD")


if __name__ == "__main__":
    main()
