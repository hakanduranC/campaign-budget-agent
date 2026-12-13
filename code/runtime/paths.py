"""Filesystem locations shared by the agent and the evaluator (no business logic)."""

from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
RULEBOOK_PATH = CODE_DIR / "rules" / "rulebook.yaml"
CANDIDATES_PATH = CODE_DIR / "config" / "policy_candidates.yaml"
OUTPUT_CSV = REPO_ROOT / "output.csv"
TRACE_DIR = CODE_DIR / "traces" / "scored"
EVALUATION_DIR = CODE_DIR / "evaluation"
CACHE_DIR = REPO_ROOT / ".cache"
ENV_FILE = REPO_ROOT / ".env"
