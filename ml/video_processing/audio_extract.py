"""Audio track extraction from video containers using FFmpeg."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ml.core.exceptions import MediaProcessingError
from ml.core.paths import find_executable


@dataclass(frozen=True)
class ExtractedAudioResult:
    """Result metadata for extracted PCM WAV audio."""

    has_audio: bool
    audio_path: str | None
    sample_rate: int
    channels: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


def extract_audio_wav(
    video_path: Path,
    output_wav_path: Path,
    sample_rate: int = 16000,
    channels: int = 1,
    has_audio: bool = True,
) -> ExtractedAudioResult:
    """Extract a mono 16-bit PCM WAV track from ``video_path`` via FFmpeg.

    If ``has_audio`` is False, skips extraction cleanly without failing so
    silent videos remain supported downstream.
    """
    if not has_audio:
        return ExtractedAudioResult(
            has_audio=False,
            audio_path=None,
            sample_rate=sample_rate,
            channels=channels,
        )

    ffmpeg_bin = find_executable("ffmpeg")
    if not ffmpeg_bin:
        raise MediaProcessingError("FFmpeg executable not found on PATH or WinGet Links.")

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    if proc.returncode != 0 or not output_wav_path.exists() or output_wav_path.stat().st_size == 0:
        raise MediaProcessingError(
            f"FFmpeg audio extraction failed for {video_path}: {proc.stderr.strip()}"
        )

    return ExtractedAudioResult(
        has_audio=True,
        audio_path=str(output_wav_path),
        sample_rate=sample_rate,
        channels=channels,
    )

