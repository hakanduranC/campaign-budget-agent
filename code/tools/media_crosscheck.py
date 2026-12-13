"""Second opinion (Gemini through agy) on the creative checks that moved money. Development tool.

    uv run --project code python code/tools/media_crosscheck.py

Writes code/evaluation/media_crosscheck.md. Needs the agy CLI and the picture cache (.cache/media)
of the run that produced the traces. Answers are kept in .cache/media_crosscheck.json between runs.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluator.media_crosscheck import crosscheck
from evaluator.raw import RawData
from runtime import paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", type=Path, default=paths.TRACE_DIR)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    ads = {ad_id: dict(row) for ad_id, row in RawData(paths.DATASET_DIR).ads.items()}
    rows = crosscheck(args.trace_dir, paths.CACHE_DIR / "media", ads, paths.CACHE_DIR / "media_crosscheck.json", args.workers)
    counts = Counter(r["agreement"].split(":")[0] for r in rows)
    lines = ["# Media cross-check", "",
             ("Every creative check where the agent's vision model (Claude) said an ad fails as delivered was given, "
             "without Claude's answer, to a second reader from another model family (Gemini). "
             "A disagreement marks the case for a person to look at; it does not change output.csv."), "",
             (f"- Checks compared: {len(rows)}  |  agree: {counts.get('agree', 0)}  |  disagree: {counts.get('DISAGREE', 0)} "
             f"|  no second opinion: {counts.get('no second opinion', 0)}"), "",
             "| case | ad | requirement | Claude | Gemini | result | what Gemini saw |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["agreement"] == "agree", r["case_id"])):
        cells = [r["case_id"], r["ad_id"], r["requirement"], r["claude"], r["gemini"], r["agreement"], r["gemini_observed"]]
        lines.append("| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in cells) + " |")
    out = paths.EVALUATION_DIR / "media_crosscheck.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} checks: {dict(counts)} -> {out}")


if __name__ == "__main__":
    main()
