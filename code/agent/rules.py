"""Map project rule IDs to named implementation choices.

The loader verifies that the rule IDs match. Engine behavior lives in Python.
Candidate policies (config/policy_candidates.yaml) are loaded separately and are never
treated as approved.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

# rule id -> (switch name, value the approved rule text implies)
APPROVED_SWITCHES: dict[str, tuple[str, str]] = {
    "R1": ("null_scope_cap", "no_cap"),
    "R2": ("limit_in_effect", "reported_and_effective_by_as_of"),
    "R3": ("limit_sources", "all_apply_latest_version"),
    "R4": ("max_outcomes_ranking", "per_dollar_divisible_total_for_blocks"),
    "R5": ("net_value_ranking", "per_dollar"),
    "R6": ("rounding", "half_even_display_exact_compare"),
    "R7": ("test_budget", "left_after_rollout"),
    "R8": ("video_audio", "transcribe_once_and_cache"),
}


@dataclass(frozen=True)
class Rulebook:
    version: int
    rules: dict[str, dict]
    switches: dict[str, str]

    def switch(self, name: str) -> str:
        return self.switches[name]

    def rule_for_switch(self, name: str) -> str:
        return next(rule_id for rule_id, (switch, _) in APPROVED_SWITCHES.items() if switch == name)


def load_rulebook(path: Path) -> Rulebook:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    rules = {rule["id"]: rule for rule in raw["rules"]}
    missing = set(rules) ^ set(APPROVED_SWITCHES)
    if missing:
        raise ValueError(f"rulebook and switch mapping differ for: {sorted(missing)}")
    return Rulebook(version=raw["version"], rules=rules,
                    switches={switch: value for switch, value in APPROVED_SWITCHES.values()})


def load_candidates(path: Path) -> dict[str, dict]:
    """Candidate policies with reversible defaults. None of them is approved."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    candidates = {item["id"]: item for item in raw["candidates"]}
    approved = [cid for cid, item in candidates.items() if item.get("status") != "unapproved"]
    if approved:
        raise ValueError(f"candidate policies must stay unapproved until the participant decides: {approved}")
    return candidates
