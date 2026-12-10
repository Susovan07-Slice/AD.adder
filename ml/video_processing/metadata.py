"""Video metadata extraction using ffprobe with OpenCV fallback."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2

from ml.core.exceptions import MediaProcessingError
from ml.core.paths import find_executable


@dataclass(frozen=True)
class VideoMetadata:
    """Normalized container and stream metadata for a source video."""

    video_id: str
    source_path: str
    filename: str
    extension: str
    file_size_bytes: int
    duration_sec: float
    fps: float
    frame_count: int
    width: int
    height: int
    video_codec: str | None
    has_audio: bool
    audio_codec: str | None
    audio_sample_rate: int | None
    audio_channels: int | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return asdict(self)


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 0.0
    try:
        return float(Fraction(rate_str))
    except (ValueError, ZeroDivisionError):
        try:
            return float(rate_str)
        except ValueError:
            return 0.0


def _probe_with_ffprobe(video_path: Path) -> dict[str, Any] | None:
    ffprobe_bin = find_executable("ffprobe")
    if not ffprobe_bin:
        return None
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def extract_video_metadata(video_path: Path, video_id: str) -> VideoMetadata:
    """Extract metadata from an MP4/MOV video without modifying the source file."""
    probe = _probe_with_ffprobe(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaProcessingError(f"OpenCV failed to open video: {video_path}")

    try:
        cv_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cv_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cv_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        cv_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()

    video_stream: dict[str, Any] | None = None
    audio_stream: dict[str, Any] | None = None
    fmt: dict[str, Any] = {}

    if probe:
        fmt = probe.get("format") or {}
        for stream in probe.get("streams") or []:
            ctype = stream.get("codec_type")
            if ctype == "video" and video_stream is None:
                video_stream = stream
            elif ctype == "audio" and audio_stream is None:
                audio_stream = stream

    fps = 0.0
    if video_stream:
        fps = _parse_rate(video_stream.get("avg_frame_rate")) or _parse_rate(
            video_stream.get("r_frame_rate")
        )
    if fps <= 0.0:
        fps = cv_fps if cv_fps > 0.0 else 0.0

    width = int((video_stream or {}).get("width") or cv_width)
    height = int((video_stream or {}).get("height") or cv_height)

    duration_sec = 0.0
    if fmt.get("duration"):
        try:
            duration_sec = float(fmt["duration"])
        except (TypeError, ValueError):
            duration_sec = 0.0
    if duration_sec <= 0.0 and video_stream and video_stream.get("duration"):
        try:
            duration_sec = float(video_stream["duration"])
        except (TypeError, ValueError):
            duration_sec = 0.0
    if duration_sec <= 0.0 and fps > 0.0 and cv_frames > 0:
        duration_sec = cv_frames / fps

    nb_frames_raw = (video_stream or {}).get("nb_frames")
    try:
        frame_count = int(nb_frames_raw) if nb_frames_raw else cv_frames
    except (TypeError, ValueError):
        frame_count = cv_frames
    if frame_count <= 0 and duration_sec > 0.0 and fps > 0.0:
        frame_count = int(round(duration_sec * fps))

    if width <= 0 or height <= 0 or duration_sec <= 0.0:
        raise MediaProcessingError(
            f"Invalid video dimensions or duration for {video_path} "
            f"(width={width}, height={height}, duration={duration_sec})"
        )

    audio_sr: int | None = None
    audio_ch: int | None = None
    if audio_stream:
        try:
            audio_sr = int(audio_stream["sample_rate"]) if audio_stream.get("sample_rate") else None
        except (TypeError, ValueError):
            audio_sr = None
        try:
            audio_ch = int(audio_stream["channels"]) if audio_stream.get("channels") else None
        except (TypeError, ValueError):
            audio_ch = None

    return VideoMetadata(
        video_id=video_id,
        source_path=str(video_path),
        filename=video_path.name,
        extension=video_path.suffix.lower(),
        file_size_bytes=video_path.stat().st_size,
        duration_sec=round(duration_sec, 4),
        fps=round(fps, 4),
        frame_count=frame_count,
        width=width,
        height=height,
        video_codec=(video_stream or {}).get("codec_name"),
        has_audio=audio_stream is not None,
        audio_codec=(audio_stream or {}).get("codec_name"),
        audio_sample_rate=audio_sr,
        audio_channels=audio_ch,
    )

