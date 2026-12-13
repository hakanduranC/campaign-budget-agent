"""Install only the public challenge inputs, pinned to the revision used in the report."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

URL = "https://github.com/interviewstreet/hackerrank-orchestrate-december26.git"
REVISION = "44cc3a7d4938176de59dc28420d9ce95839f380a"
ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    target = ROOT / "dataset"
    if target.exists() or target.is_symlink():
        raise SystemExit(f"{target} already exists. Leaving it untouched.")
    with TemporaryDirectory(dir=ROOT, prefix=".challenge-") as tmp:
        subprocess.run(["git", "init", "--quiet"], cwd=tmp, check=True)
        subprocess.run(["git", "fetch", "--depth=1", "--quiet", URL, REVISION], cwd=tmp, check=True)
        subprocess.run(["git", "checkout", REVISION, "--", "dataset"], cwd=tmp, check=True)
        (Path(tmp) / "dataset").rename(target)
    print(f"Installed {target} from {REVISION[:12]}")


if __name__ == "__main__":
    main()
