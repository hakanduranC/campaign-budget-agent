"""Read KEY=VALUE pairs from .env without a third-party library.

Values are returned to the caller and are never written to os.environ, logs or traces.
Keeping the API key out of the process environment matters: the development backend
(Claude Agent SDK) prefers ANTHROPIC_API_KEY over the subscription login when it sees one.
"""

from pathlib import Path


def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values
