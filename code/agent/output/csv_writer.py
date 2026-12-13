"""Writes output.csv exactly as the contract asks: fixed header, UTF-8, LF, compact JSON cells."""

import csv
from pathlib import Path

from contracts.output import JSON_COLUMNS, OUTPUT_HEADER, compact_json


def write_output(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(OUTPUT_HEADER)
        for row in rows:
            writer.writerow([compact_json(row[col]) if col in JSON_COLUMNS else row[col] for col in OUTPUT_HEADER])
