"""The evaluator's own read-only view of the dataset.

Deliberately separate from the agent's loader: the evaluator rebuilds what it needs from the raw
files with its own queries, so a retrieval mistake in the agent is not copied into the check.
"""

import csv
import sqlite3
from pathlib import Path


def query(dataset_dir: Path, table: str, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
    uri = f"file:{dataset_dir / (table + '.sqlite')}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def requests_by_case(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


class RawData:
    """Small indexes over the raw tables, keyed the way the checks need them."""

    def __init__(self, dataset_dir: Path) -> None:
        self.scopes = {r["scope_id"]: r for r in query(dataset_dir, "case_scopes", "SELECT * FROM case_scopes")}
        self.deliveries = query(dataset_dir, "delivery_report", "SELECT * FROM delivery_report")
        self.ads = {r["ad_id"]: r for r in query(dataset_dir, "ads", "SELECT * FROM ads")}
        self.report_dates: dict[str, str] = {}
        for table, key in (("outcome_reports", "report_id"), ("secondary_reports", "report_id"),
                           ("ad_limits", "limit_id"), ("ab_tests", "comparison_id"),
                           ("video_segment_metrics", "segment_report_id")):
            for r in query(dataset_dir, table, f"SELECT {key}, reported_on FROM {table}"):
                # a comparison has one row per arm delivery: keep its earliest report date
                self.report_dates[r[key]] = min(r["reported_on"], self.report_dates.get(r[key], r["reported_on"]))
        self.limits = query(dataset_dir, "ad_limits", "SELECT * FROM ad_limits")
        self.outcomes = query(dataset_dir, "outcome_reports",
                              "SELECT * FROM outcome_reports WHERE stage = 'outcome' ORDER BY reported_on, report_id")
        self.secondaries = query(dataset_dir, "secondary_reports",
                                 "SELECT * FROM secondary_reports ORDER BY reported_on, report_id")
        self.ads_in_scope: dict[str, set[str]] = {}
        for d in self.deliveries:
            self.ads_in_scope.setdefault(d["scope_id"], set()).add(d["ad_id"])
        self.known_ids = (set(self.scopes) | set(self.ads) | set(self.report_dates)
                          | {d["delivery_id"] for d in self.deliveries})

    def latest_outcome(self, delivery_id: str, event: str, as_of: str):
        rows = [r for r in self.outcomes if r["delivery_id"] == delivery_id and r["event"] == event
                and r["reported_on"] <= as_of]
        return rows[-1] if rows else None

    def latest_secondary(self, delivery_id: str, metric: str, as_of: str):
        rows = [r for r in self.secondaries if r["delivery_id"] == delivery_id and r["metric"] == metric
                and r["reported_on"] <= as_of]
        return rows[-1] if rows else None
