"""Non-destructive preview clip generation using FFmpeg."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ml.core.exceptions import MediaProcessingError
from ml.core.paths import find_executable


@dataclass(frozen=True)
class PreviewClipResult:
    """Metadata describing an exported preview clip."""

    clip_path: str
    center_sec: float
    start_sec: float
    end_sec: float
    duration_sec: float
    video_encoder: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize preview clip metadata to a JSON-compatible dictionary."""
        return asdict(self)


@lru_cache(maxsize=4)
def _select_video_encoder(ffmpeg_bin: str) -> str:
    """Pick the best available MP4-compatible H.264/MPEG4 encoder."""
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    available = proc.stdout if proc.returncode == 0 else ""
    for candidate in ("libx264", "libopenh264", "h264_mf", "mpeg4"):
        if candidate in available:
            return candidate
    return "mpeg4"


def export_preview_clip(
    video_path: Path,
    output_clip_path: Path,
    center_sec: float,
    video_duration_sec: float,
    pre_pad_sec: float = 8.0,
    post_pad_sec: float = 8.0,
    has_audio: bool = True,
) -> PreviewClipResult:
    """Export a short preview MP4 clip around ``center_sec`` without altering source."""
    if video_duration_sec <= 0.0:
        raise MediaProcessingError("video_duration_sec must be positive.")

    ffmpeg_bin = find_executable("ffmpeg")
    if not ffmpeg_bin:
        raise MediaProcessingError("FFmpeg executable not found.")

    start_sec = max(0.0, round(center_sec - pre_pad_sec, 3))
    end_sec = min(video_duration_sec, round(center_sec + post_pad_sec, 3))
    clip_dur = round(end_sec - start_sec, 3)
    if clip_dur <= 0.0:
        raise MediaProcessingError(
            f"Invalid clip bounds [{start_sec}, {end_sec}] for center_sec={center_sec}."
        )

    encoder = _select_video_encoder(ffmpeg_bin)
    output_clip_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{clip_dur:.3f}",
        "-c:v",
        encoder,
        "-pix_fmt",
        "yuv420p",
    ]
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(output_clip_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    if (
        proc.returncode != 0
        or not output_clip_path.exists()
        or output_clip_path.stat().st_size == 0
    ):
        raise MediaProcessingError(
            f"Failed to export preview clip at {center_sec}s: {proc.stderr.strip()}"
        )

    return PreviewClipResult(
        clip_path=str(output_clip_path),
        center_sec=round(center_sec, 3),
        start_sec=start_sec,
        end_sec=end_sec,
        duration_sec=clip_dur,
        video_encoder=encoder,
    )

