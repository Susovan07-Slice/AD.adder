"""Phase 2 tests for video metadata, audio extraction, sampling, scenes, clips, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.core.config import load_config
from ml.core.paths import find_executable
from ml.video_processing import (
    export_preview_clip,
    run_video_preprocessing,
    sample_frames_in_intervals,
)


def _create_synthetic_av_mp4(target_path: Path) -> Path:
    """Build a 6-second 2-scene MP4 with audio using OpenCV + FFmpeg."""
    ffmpeg_bin = find_executable("ffmpeg")
    assert ffmpeg_bin is not None

    raw_video = target_path.with_name("raw_silent.avi")
    fps = 24
    width, height = 640, 480
    writer = cv2.VideoWriter(
        str(raw_video),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    try:
        # Scene 1 (0-3s): dark solid frame
        frame1 = np.zeros((height, width, 3), dtype=np.uint8)
        frame1[:, :] = (20, 20, 180)
        # Scene 2 (3-6s): bright contrasting frame with rectangle
        frame2 = np.full((height, width, 3), (235, 220, 40), dtype=np.uint8)
        cv2.rectangle(frame2, (120, 80), (520, 400), (255, 255, 255), -1)

        for idx in range(fps * 6):
            writer.write(frame1 if idx < fps * 3 else frame2)
    finally:
        writer.release()

    # Mux with synthetic 440Hz sine audio into MP4
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_video),
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=6",
        "-c:v",
        "libopenh264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(target_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        # Fallback to mpeg4 if openh264 is unavailable on a test runner
        cmd[cmd.index("libopenh264")] = "mpeg4"
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    raw_video.unlink(missing_ok=True)
    return target_path


def _create_silent_mov(target_path: Path) -> Path:
    """Build a 3-second silent MOV container via FFmpeg."""
    ffmpeg_bin = find_executable("ffmpeg")
    assert ffmpeg_bin is not None
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=green:s=320x240:d=3:r=20",
        "-c:v",
        "mpeg4",
        "-an",
        str(target_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    return target_path


def test_video_preprocessing_mp4_and_cache_hit(tmp_path: Path) -> None:
    mp4_path = _create_synthetic_av_mp4(tmp_path / "test_video.mp4")
    source_bytes_before = mp4_path.stat().st_size

    cfg = load_config()
    cfg.paths.cache_dir = tmp_path / "cache"
    cfg.video.sparse_interval_sec = 2.0
    cfg.video.target_frame_height = 240

    first = run_video_preprocessing(mp4_path, cfg)
    assert first.cache_hit is False
    assert first.metadata.extension == ".mp4"
    assert first.metadata.duration_sec == pytest.approx(6.0, abs=0.4)
    assert first.metadata.has_audio is True
    assert first.audio.audio_path is not None and Path(first.audio.audio_path).exists()
    assert len(first.sparse_frames) == 3  # 0s, 2s, 4s
    assert all(f.height == 240 for f in first.sparse_frames)
    assert len(first.scenes) >= 2  # scene cut at 3.0s

    artifact_dir = Path(first.artifact_dir)
    assert (artifact_dir / "metadata.json").exists()
    assert (artifact_dir / "scenes.json").exists()
    assert (artifact_dir / "frames_index.json").exists()
    assert (artifact_dir / "analysis.log").exists()

    # Second run hits cache without recomputing
    second = run_video_preprocessing(mp4_path, cfg)
    assert second.cache_hit is True
    assert second.video_id == first.video_id
    assert len(second.sparse_frames) == len(first.sparse_frames)

    # Source video remains untouched
    assert mp4_path.exists() and mp4_path.stat().st_size == source_bytes_before


def test_dense_sampling_and_preview_clip(tmp_path: Path) -> None:
    mp4_path = _create_synthetic_av_mp4(tmp_path / "clip_source.mp4")
    cfg = load_config()
    cfg.paths.cache_dir = tmp_path / "cache"

    res = run_video_preprocessing(mp4_path, cfg)
    dense_dir = Path(res.artifact_dir) / "dense_frames"
    dense_frames = sample_frames_in_intervals(
        video_path=mp4_path,
        output_dir=dense_dir,
        intervals=[(2.0, 4.0)],
        fps=res.metadata.fps,
        duration_sec=res.metadata.duration_sec,
        interval_sec=0.5,
        target_height=240,
    )
    assert len(dense_frames) >= 4
    assert all(2.0 <= f.timestamp_sec <= 4.1 for f in dense_frames)
    assert all(f.sampling_mode == "dense" for f in dense_frames)

    preview = export_preview_clip(
        video_path=mp4_path,
        output_clip_path=tmp_path / "previews" / "candidate_3s.mp4",
        center_sec=3.0,
        video_duration_sec=res.metadata.duration_sec,
        pre_pad_sec=1.5,
        post_pad_sec=1.5,
        has_audio=res.metadata.has_audio,
    )
    assert Path(preview.clip_path).exists()
    assert preview.start_sec == pytest.approx(1.5, abs=0.01)
    assert preview.end_sec == pytest.approx(4.5, abs=0.01)


def test_silent_mov_supported_gracefully(tmp_path: Path) -> None:
    mov_path = _create_silent_mov(tmp_path / "silent.mov")
    cfg = load_config()
    cfg.paths.cache_dir = tmp_path / "cache"
    cfg.video.sparse_interval_sec = 1.5

    res = run_video_preprocessing(mov_path, cfg)
    assert res.metadata.extension == ".mov"
    assert res.metadata.has_audio is False
    assert res.audio.has_audio is False
    assert res.audio.audio_path is None
    assert len(res.sparse_frames) >= 2
    assert len(res.scenes) == 1


def test_analyse_video_cli(tmp_path: Path) -> None:
    mp4_path = _create_synthetic_av_mp4(tmp_path / "cli_input.mp4")
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/analyse_video.py",
            "--input",
            str(mp4_path),
            "--output-dir",
            str(out_dir),
            "--skip-audio",
            "--skip-features",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["metadata"]["filename"] == "cli_input.mp4"
    assert (out_dir / "metadata.json").exists()
    assert (out_dir / "audio.wav").exists()
    assert (out_dir / "scenes.json").exists()
    assert (out_dir / "frames").is_dir()

