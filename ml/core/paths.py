"""Safe file handling, cache key hashing, and binary discovery utilities."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ml.core.exceptions import VideoValidationError


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest for a file without loading it all into RAM."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def compute_config_hash(config_payload: dict[str, Any]) -> str:
    """Create a short deterministic hash for pipeline stage caching."""
    canonical = json.dumps(config_payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def validate_video_path(video_path: Path, supported_extensions: list[str]) -> Path:
    """Validate that an input video exists, is a file, and uses an allowed format."""
    resolved = video_path.expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        raise VideoValidationError(f"Video file does not exist: {video_path}")
    if resolved.stat().st_size == 0:
        raise VideoValidationError(f"Video file is empty: {video_path}")
    ext = resolved.suffix.lower()
    allowed = {item.lower() for item in supported_extensions}
    if ext not in allowed:
        raise VideoValidationError(
            f"Unsupported video extension '{ext}'. Supported: {sorted(allowed)}"
        )
    return resolved


def get_video_artifact_dir(cache_root: Path, video_sha256: str) -> Path:
    """Return and ensure the per-video artifact cache directory."""
    target = cache_root / video_sha256[:16]
    target.mkdir(parents=True, exist_ok=True)
    return target


@contextmanager
def safe_temp_dir(prefix: str = "ad_adder_") -> Iterator[Path]:
    """Yield an isolated temporary directory that cleans up automatically."""
    with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
        yield Path(tmp)


def find_executable(name: str) -> str | None:
    """Locate an executable on PATH or Windows WinGet Links."""
    direct = shutil.which(name)
    if direct:
        return direct
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        candidate = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
        if candidate.exists():
            return str(candidate)
    return None

