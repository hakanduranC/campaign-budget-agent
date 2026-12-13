"""Writes code/evaluation/usage_report.md from the usage log of every model call ever made.

    uv run --project code python code/tools/usage_report.py

The log (.cache/usage_log.jsonl) gets one line per real call: online API calls, batch API calls
(half price) and development calls on the Claude login (not billed). Replayed cache hits are free
and are not logged. Prices are the per-million-token values in runtime/usage.py.
"""

import json
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime import paths
from runtime.usage import PRICES_PER_MTOK


def main() -> None:
    log = paths.CACHE_DIR / "usage_log.jsonl"
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    groups: dict[tuple, dict] = defaultdict(lambda: {"calls": 0, "failed": 0, "in": 0, "out": 0, "usd": Decimal(0)})
    for e in entries:
        key = (e["stage"], e["backend"], e.get("mode", "online"), e["model"])
        g = groups[key]
        g["calls"] += 1
        g["failed"] += not e["ok"]
        g["in"] += e["input_tokens"]
        g["out"] += e["output_tokens"]
        g["usd"] += Decimal(e["cost_usd"])
    total = sum((g["usd"] for g in groups.values()), Decimal(0))
    lines = ["# Usage report", "",
             (f"All model calls made while building and running the agent ({len(entries)} calls). "
             "Costs are computed from the token counts the API returned."), "",
             f"- Total API spend: **{total:.2f} USD**",
             (f"- First call: {min(e['at'] for e in entries) if entries else 'n/a'}  |  "
             f"last call: {max(e['at'] for e in entries) if entries else 'n/a'}"),
             ("- Batch calls are billed at half price. Calls on the Claude login (claude_agent_sdk) and the transcript "
             "calls through the agy CLI draw no API credit."), "",
             "| stage | backend | mode | model | calls | failed | input tokens | output tokens | USD |", "|---|---|---|---|---|---|---|---|---|"]
    for (stage, backend, mode, model), g in sorted(groups.items()):
        lines.append(f"| {stage} | {backend} | {mode} | {model} | {g['calls']} | {g['failed']} | {g['in']:,} | {g['out']:,} | {g['usd']:.2f} |")
    lines += ["", "Prices used (USD per million tokens, input / output): "
              + "; ".join(f"{m} {i} / {o}" for m, (i, o) in PRICES_PER_MTOK.items()) + ".",
              "Cache reads are counted at 0.1x and cache writes at 1.25x of the input price.", ""]
    logged_sdk = sum(g["calls"] for (_, backend, _, _), g in groups.items() if backend == "claude_agent_sdk")
    early = defaultdict(lambda: [0, 0, 0])
    for path in (paths.CACHE_DIR / "llm").glob("*.json"):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("backend") == "claude_agent_sdk":
            row = early[(saved.get("stage"), saved.get("model"))]
            row[0], row[1], row[2] = row[0] + 1, row[1] + saved["input_tokens"], row[2] + saved["output_tokens"]
    if early:
        lines += ["## Development calls on the Claude login (not billed)", "",
                  (f"Answers kept in the replay cache from Claude Agent SDK calls ({logged_sdk} of them are also in the "
                  "table above; the earlier ones were made before the usage log existed). Each of these calls carries "
                  "about 17 thousand tokens of the SDK's own system prompt."), "",
                  "| stage | model | answers kept | input tokens | output tokens |", "|---|---|---|---|---|"]
        lines += [f"| {stage} | {model} | {n} | {tin:,} | {tout:,} |" for (stage, model), (n, tin, tout) in sorted(early.items())]
        lines.append("")
    out = paths.EVALUATION_DIR / "usage_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"total API spend {total:.2f} USD in {len(entries)} calls -> {out}")


if __name__ == "__main__":
    main()
