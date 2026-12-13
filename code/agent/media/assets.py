"""Media assets: identity by content hash, basic facts, frames and crops.

A file is identified by the sha256 of its bytes, never by its name, so renaming a file cannot
change a decision. Frames and crops are derived files under .cache/media/ and can be rebuilt.
"""

import hashlib
import json
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from runtime import paths

MEDIA_CACHE = paths.CACHE_DIR / "media"
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
VIDEO_TYPES = {".mp4", ".mov", ".webm"}


@dataclass(frozen=True)
class Asset:
    path: Path
    sha256: str
    kind: str  # image | video | unknown
    width: int
    height: int
    duration_ms: int  # 0 for images
    has_audio: bool


@lru_cache(maxsize=512)
def inspect(path: Path) -> Asset | None:
    """Facts about one media file, or None when the file is missing or unreadable."""
    if not path.is_file():
        return None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    suffix = path.suffix.lower()
    if suffix in IMAGE_TYPES:
        from PIL import Image

        try:
            with Image.open(path) as image:
                width, height = image.size
        except OSError:
            return None
        return Asset(path, digest, "image", width, height, 0, False)
    if suffix in VIDEO_TYPES:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
            capture_output=True, text=True, check=False)
        if probe.returncode != 0:
            return None
        info = json.loads(probe.stdout)
        video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
        if video is None:
            return None
        audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
        duration = float(info.get("format", {}).get("duration") or video.get("duration") or 0)
        return Asset(path, digest, "video", int(video.get("width", 0)), int(video.get("height", 0)),
                     round(duration * 1000), audio)
    return Asset(path, digest, "unknown", 0, 0, 0, False)


def frame_at(asset: Asset, ms: int, max_side: int = 640) -> Path | None:
    """One video frame at `ms` from the start, scaled so the longer side is at most `max_side`."""
    target = MEDIA_CACHE / "frames" / asset.sha256 / f"{ms:07d}_{max_side}.jpg"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    scale = f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{ms / 1000:.3f}", "-i", str(asset.path), "-frames:v", "1",
         "-vf", scale, "-q:v", "4", str(target)], capture_output=True, text=True, check=False)
    return target if result.returncode == 0 and target.exists() else None


def image_view(asset: Asset, keep: str = "full", fraction: float = 1.0, max_side: int = 1024) -> Path | None:
    """The image as shown: full, or only the kept `fraction` at the top, bottom, left or right edge."""
    from PIL import Image

    target = MEDIA_CACHE / "views" / asset.sha256 / f"{keep}_{round(fraction * 1000):04d}_{max_side}.jpg"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(asset.path) as image:
            image = image.convert("RGB")
            width, height = image.size
            box = {"full": (0, 0, width, height),
                   "top": (0, 0, width, round(height * fraction)),
                   "bottom": (0, height - round(height * fraction), width, height),
                   "left": (0, 0, round(width * fraction), height),
                   "right": (width - round(width * fraction), 0, width, height)}.get(keep)
            if box is None or box[2] <= box[0] or box[3] <= box[1]:
                return None
            image = image.crop(box)
            image.thumbnail((max_side, max_side))
            image.save(target, "JPEG", quality=88)
    except OSError:
        return None
    return target


def sample_times(start_ms: int, end_ms: int, step_ms: int = 700, limit: int = 8) -> list[int]:
    """Evenly spread frame times inside [start_ms, end_ms), at most `limit` of them."""
    if end_ms <= start_ms:
        return []
    count = max(1, min(limit, (end_ms - start_ms) // step_ms + 1))
    width = (end_ms - start_ms) / count
    return [round(start_ms + width * (i + 0.5)) for i in range(count)]
