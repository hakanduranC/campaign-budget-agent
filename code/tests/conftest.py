import csv
import json

import pytest

from agent.data.loader import build_pack, load_requests
from agent.data.repository import Repository
from agent.rules import load_rulebook
from runtime import paths


@pytest.fixture(scope="session")
def repo():
    return Repository(paths.DATASET_DIR)


@pytest.fixture(scope="session")
def rules():
    return load_rulebook(paths.RULEBOOK_PATH)


@pytest.fixture(scope="session")
def scored():
    return {r.case_id: r for r in load_requests(paths.DATASET_DIR / "marketing_requests.csv")}


@pytest.fixture(scope="session")
def samples():
    return {r.case_id: r for r in load_requests(paths.DATASET_DIR / "sample_marketing_requests.csv")}


@pytest.fixture(scope="session")
def sample_answers():
    with (paths.DATASET_DIR / "sample_output.csv").open(encoding="utf-8", newline="") as handle:
        return {row["case_id"]: {k: (json.loads(v) if k.endswith("_json") else v) for k, v in row.items()}
                for row in csv.DictReader(handle)}


@pytest.fixture(scope="session")
def pack_of(repo, scored, samples):
    def build(case_id):
        return build_pack(repo, scored.get(case_id) or samples[case_id])
    return build
