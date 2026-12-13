"""Make the speech transcripts for all dataset videos once (rule R8). Development tool.

    uv run --project code python code/tools/transcribe.py            # only missing transcripts
    uv run --project code python code/tools/transcribe.py --redo     # all again

Needs the agy CLI (Gemini). The pipeline itself only reads the saved transcripts.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.media import assets, transcript
from runtime import paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    videos = [a for p in sorted((paths.DATASET_DIR / "media").rglob("*")) if (a := assets.inspect(p)) and a.kind == "video"]
    todo = [a for a in videos if args.redo or not transcript.saved_path(a).exists()]
    print(f"{len(videos)} videos, {len(todo)} to transcribe")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for asset, record in zip(todo, pool.map(transcript.transcribe_with_agy, todo), strict=True):
            words = sum(len(s["text"].split()) for s in record["segments"])
            print(f"{asset.sha256[:12]} {asset.duration_ms / 1000:6.1f}s  {record['status']:11s} "
                  f"segments={len(record['segments'])} words={words} dropped={len(record['dropped'])} "
                  f"{record.get('reason', '')}")


if __name__ == "__main__":
    main()
