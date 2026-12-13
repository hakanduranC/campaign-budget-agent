"""Fails if solution code names a specific case, scope, ad, delivery or report id.

Decisions must come from evidence, never from an id. Tests may use ids as fixtures, so only
the agent, evaluator, runtime and contract packages and the entry scripts are scanned.
"""

import re
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
PATTERN = re.compile(r"\b(?:case|scope|ad|delivery|outcome-report|secondary-report|ad-limit|ab-test)_\d+\b")
SCANNED = ["agent", "evaluator", "runtime", "contracts", "main.py", "evaluation/main.py"]


def docstring_lines(text: str) -> set[int]:
    """Line numbers inside triple-quoted blocks (usage examples in docstrings may show ids)."""
    inside, lines = False, set()
    for number, line in enumerate(text.splitlines(), 1):
        quotes = line.count('"""')
        if inside or quotes:
            lines.add(number)
        if quotes % 2:
            inside = not inside
    return lines


def findings() -> list[str]:
    found = []
    for entry in SCANNED:
        target = CODE_DIR / entry
        files = [target] if target.is_file() else sorted(target.rglob("*.py"))
        for path in files:
            text = path.read_text(encoding="utf-8")
            skip = docstring_lines(text)
            for number, line in enumerate(text.splitlines(), 1):
                if number not in skip and PATTERN.search(line.split("#", 1)[0]):
                    found.append(f"{path.relative_to(CODE_DIR)}:{number}: {line.strip()}")
    return found


if __name__ == "__main__":
    problems = findings()
    print("\n".join(problems) if problems else "no hardcoded ids in solution code")
    sys.exit(1 if problems else 0)
