"""Read-only access to the supplied dataset.

SQLite files are opened with mode=ro so nothing can be created or changed. Tables are small
(about 12,000 rows in total), so each is read once and indexed in memory by its natural keys.
"""

import csv
import sqlite3
from collections import defaultdict
from pathlib import Path

TABLES = {
    "case_scopes": "scope_id",
    "ads": "ad_id",
    "delivery_report": "delivery_id",
    "outcome_reports": "report_id",
    "secondary_reports": "report_id",
    "ad_limits": "limit_id",
    "ab_tests": None,
    "video_segment_metrics": None,
}


def read_table(dataset_dir: Path, table: str) -> list[dict]:
    uri = f"file:{dataset_dir / (table + '.sqlite')}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(f"SELECT * FROM {table}")]


def read_requests(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class Repository:
    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self.tables = {name: read_table(dataset_dir, name) for name in TABLES}
        self.scopes = {r["scope_id"]: r for r in self.tables["case_scopes"]}
        self.ads = {r["ad_id"]: r for r in self.tables["ads"]}
        self.deliveries = {r["delivery_id"]: r for r in self.tables["delivery_report"]}
        self.scopes_by_case = self._group("case_scopes", "case_id")
        self.deliveries_by_scope = self._group("delivery_report", "scope_id")
        self.deliveries_by_ad = self._group("delivery_report", "ad_id")
        self.ads_by_campaign = self._group("ads", "campaign_id")
        self.outcomes_by_delivery = self._group("outcome_reports", "delivery_id")
        self.secondary_by_delivery = self._group("secondary_reports", "delivery_id")
        self.limits_by_scope = self._group("ad_limits", "scope_id")
        self.ab_by_delivery = self._group("ab_tests", "delivery_id")
        self.ab_by_comparison = self._group("ab_tests", "comparison_id")
        self.segments_by_delivery = self._group("video_segment_metrics", "delivery_id")

    def _group(self, table: str, key: str) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in self.tables[table]:
            if row[key] is not None:
                grouped[row[key]].append(row)
        return grouped

    def brief_path(self, campaign_id: str) -> Path | None:
        """Briefs are named by brand; match on the 'Campaign ID' line inside the file."""
        if not hasattr(self, "_briefs"):
            self._briefs: dict[str, Path] = {}
            for path in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
                text = path.read_text(encoding="utf-8")
                for line in text.splitlines():
                    if "campaign_" in line and "Campaign ID" in line:
                        token = next(t for t in line.replace("`", " ").split() if t.startswith("campaign_"))
                        self._briefs[token.strip(".,*")] = path
                        break
        return self._briefs.get(campaign_id)

    def integrity_problems(self) -> list[str]:
        """Referential and grain checks. An empty list means the dataset is safe to load."""
        problems: list[str] = []
        for table, key in TABLES.items():
            if key:
                keys = [r[key] for r in self.tables[table]]
                if len(keys) != len(set(keys)):
                    problems.append(f"{table}: duplicate primary key {key}")
        for d in self.tables["delivery_report"]:
            if d["scope_id"] not in self.scopes:
                problems.append(f"delivery {d['delivery_id']}: unknown scope")
            if d["ad_id"] not in self.ads:
                problems.append(f"delivery {d['delivery_id']}: unknown ad")
        for table in ("outcome_reports", "secondary_reports", "ab_tests", "video_segment_metrics"):
            for r in self.tables[table]:
                if r["delivery_id"] not in self.deliveries:
                    problems.append(f"{table}: unknown delivery {r['delivery_id']}")
        for lim in self.tables["ad_limits"]:
            if lim["scope_id"] not in self.scopes or lim["ad_id"] not in self.ads:
                problems.append(f"ad_limit {lim['limit_id']}: unknown scope or ad")
        return problems
