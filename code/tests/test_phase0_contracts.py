"""Phase 0: contracts, rule mapping, candidate profile, lints, budget guard."""

import csv
import subprocess
import sys
from decimal import Decimal

import pytest
import yaml

from agent.rules import APPROVED_SWITCHES, load_candidates, load_rulebook
from contracts.output import OUTPUT_HEADER
from runtime import paths
from runtime.envfile import read_env_file
from runtime.usage import BudgetExceeded, UsageLedger


def test_output_header_matches_the_published_template():
    with (paths.DATASET_DIR / "output.csv").open(encoding="utf-8", newline="") as handle:
        assert next(csv.reader(handle)) == OUTPUT_HEADER


def test_every_approved_rule_has_a_switch(rules):
    assert sorted(rules.rules) == [f"R{i}" for i in range(1, 9)]
    assert set(rules.rules) == set(APPROVED_SWITCHES)
    assert rules.switch("null_scope_cap") == "no_cap" and rules.rule_for_switch("null_scope_cap") == "R1"


def test_rulebook_and_switches_cannot_drift(tmp_path):
    raw = yaml.safe_load(paths.RULEBOOK_PATH.read_text(encoding="utf-8"))
    raw["rules"].append({"id": "R99", "name": "unmapped"})
    path = tmp_path / "rulebook.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_rulebook(path)


def test_no_candidate_policy_is_approved(tmp_path):
    candidates = load_candidates(paths.CANDIDATES_PATH)
    assert {"P7", "P9", "P18"} <= set(candidates)
    assert all(item["status"] == "unapproved" for item in candidates.values())
    path = tmp_path / "candidates.yaml"
    path.write_text("candidates:\n  - {id: P7, status: approved, default: x}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_candidates(path)


def test_no_hardcoded_ids_in_solution_code():
    result = subprocess.run([sys.executable, str(paths.CODE_DIR / "tools" / "lint_hardcode.py")],
                            check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout


def test_evaluator_does_not_import_agent_code():
    for path in list((paths.CODE_DIR / "evaluator").rglob("*.py")) + [paths.CODE_DIR / "evaluation" / "main.py"]:
        text = path.read_text(encoding="utf-8")
        assert "from agent" not in text and "import agent" not in text, path


def test_env_file_is_read_without_touching_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("EXAMPLE_SECRET", raising=False)
    path = tmp_path / ".env"
    path.write_text("# comment\nEXAMPLE_SECRET=abc\n", encoding="utf-8")
    assert read_env_file(path) == {"EXAMPLE_SECRET": "abc"}
    import os
    assert "EXAMPLE_SECRET" not in os.environ


def test_budget_guard_refuses_a_call_over_the_ceiling():
    ledger = UsageLedger(max_api_usd=Decimal("0.01"))
    ledger.check_budget("claude-haiku-5-5", 1_000, 1_000)  # far below the ceiling
    ledger.record("compile", "anthropic", "claude-opus-5-5", 2_000, 100, billed=True)  # 0.01 USD
    with pytest.raises(BudgetExceeded):
        ledger.check_budget("claude-opus-5-5", 1_000, 100)
    ledger.record("dev", "claude_agent_sdk", "claude-opus-5-5", 9_000_000, 0, billed=False)
    assert ledger.billed_usd == Decimal("0.01")  # subscription calls never count as API spend


def test_text_mode_answers_may_leave_out_null_fields():
    """A batch answer that omits a nullable field is completed with null instead of being paid for twice."""
    from types import SimpleNamespace

    from agent.writer.write import Written
    from runtime.llm import AnthropicClient, LLMRequest

    def message(text):
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn")

    request = LLMRequest(stage="writer", model="m", system="s", prompt="p", schema=Written, prompt_version="v")
    answer = ('{"rationale": "Use ad_1.", "creative_recommendations": [], "evidence": [], "comparisons": [{"status": "analyzed", '
              '"comparison_id": "ab-test_1", "arms": ["arm_01", "arm_02"], "varied": ["copy"], "held_fixed": [], "finding": "f"}]}')
    data, _text, problem = AnthropicClient._parse_text(message(answer), request)
    assert problem is None and data["comparisons"][0]["decision_rule"] is None
    data, _text, problem = AnthropicClient._parse_text(message(answer.replace('"Use ad_1."', "12")), request)
    assert data is None and "invalid JSON" in problem  # a wrong type is still refused
