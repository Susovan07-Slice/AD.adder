"""Phase 4 tests for OpenCLIP visual extraction, transcript embeddings, and caching."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.audio_processing.transcriber import TranscriptSegment
from ml.core.config import load_config
from ml.core.device import DeviceManager
from ml.core.paths import find_executable
from ml.feature_extraction import (
    DEFAULT_VISUAL_PROMPTS,
    extract_clip_features,
    extract_transcript_features,
    run_feature_extraction,
)
from ml.video_processing.frames import SampledFrame


def _make_sample_frames(base_dir: Path) -> list[SampledFrame]:
    base_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (0, 0.0, (30, 60, 180)),
        (30, 1.0, (35, 65, 185)),   # Visually similar to frame 0
        (60, 2.0, (240, 240, 40)),  # Sharp visual transition
    ]
    frames: list[SampledFrame] = []
    for idx, ts, color in specs:
        img = np.full((240, 320, 3), color, dtype=np.uint8)
        if idx == 60:
            cv2.rectangle(img, (60, 40), (260, 200), (255, 255, 255), -1)
        p = base_dir / f"frame_{idx}.jpg"
        cv2.imwrite(str(p), img)
        frames.append(
            SampledFrame(
                frame_index=idx,
                timestamp_sec=ts,
                path=str(p),
                width=320,
                height=240,
                sampling_mode="sparse",
            )
        )
    return frames


def test_empty_inputs_handled_gracefully() -> None:
    dm = DeviceManager(requested_device="cpu")
    vis = extract_clip_features(frames=[], device_manager=dm)
    assert vis.embedding_dim == 0
    assert vis.frame_summaries == []

    txt = extract_transcript_features(segments=[], device_manager=dm)
    assert txt.embedding_dim == 0
    assert txt.segments == []


def test_live_clip_and_text_features_with_stage_caching(tmp_path: Path) -> None:
    frames = _make_sample_frames(tmp_path / "frames")
    segments = [
        TranscriptSegment(
            segment_index=0,
            start_sec=0.0,
            end_sec=2.5,
            text="Wait until you see what is inside this mystery box!",
            avg_logprob=-0.2,
            no_speech_prob=0.02,
            words=[],
        ),
        TranscriptSegment(
            segment_index=1,
            start_sec=3.0,
            end_sec=6.0,
            text="Important safety warning: always wear protective gloves to avoid injury.",
            avg_logprob=-0.2,
            no_speech_prob=0.02,
            words=[],
        ),
    ]

    cfg = load_config()
    cfg.runtime.gpu_batch_size = 2  # Exercise multi-batch loop on 3 frames
    dm = DeviceManager(
        requested_device="auto",
        use_mixed_precision=cfg.runtime.use_mixed_precision,
        gpu_batch_size=2,
        cpu_batch_size=2,
    )
    art_dir = tmp_path / "artifacts"

    first = run_feature_extraction(
        video_id="vid_phase4_test",
        artifact_dir=art_dir,
        frames=frames,
        cfg=cfg,
        transcript_segments=segments,
        device_manager=dm,
        tag="sparse",
    )
    assert first.cache_hit is False
    assert first.visual.embeddings.dtype == np.float16
    assert first.visual.embeddings.shape[0] == 3
    assert first.visual.embedding_dim == 512
    assert first.visual.prompt_similarities.shape == (3, len(DEFAULT_VISUAL_PROMPTS))

    # L2-normalized embedding check
    norms = np.linalg.norm(first.visual.embeddings.astype(np.float32), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-2)

    # Frame 2 (sharp visual change) should have higher visual_change_delta than Frame 1
    assert first.visual.frame_summaries[2].visual_change_delta > first.visual.frame_summaries[1].visual_change_delta

    # Transcript semantic cues should distinguish anticipation vs safety risk
    assert first.text is not None
    assert len(first.text.segments) == 2
    assert first.text.segments[0].anticipation_sim > first.text.segments[0].risk_sim
    assert first.text.segments[0].curiosity_keyword_hits >= 2
    assert first.text.segments[1].risk_sim > first.text.segments[1].anticipation_sim
    assert first.text.segments[1].risk_keyword_hits >= 2

    # Second run hits cache
    second = run_feature_extraction(
        video_id="vid_phase4_test",
        artifact_dir=art_dir,
        frames=frames,
        cfg=cfg,
        transcript_segments=segments,
        device_manager=dm,
        tag="sparse",
    )
    assert second.cache_hit is True
    assert np.allclose(second.visual.embeddings, first.visual.embeddings)

    # Dense tag caches independently without overwriting sparse
    dense = run_feature_extraction(
        video_id="vid_phase4_test",
        artifact_dir=art_dir,
        frames=frames[:2],
        cfg=cfg,
        transcript_segments=None,
        device_manager=dm,
        tag="dense",
    )
    assert dense.cache_hit is False
    assert (art_dir / "visual_features_sparse.npz").exists()
    assert (art_dir / "visual_features_dense.npz").exists()


def test_clip_cpu_fallback(tmp_path: Path) -> None:
    frames = _make_sample_frames(tmp_path / "cpu_frames")[:2]
    cfg = load_config()
    dm_cpu = DeviceManager(requested_device="cpu", cpu_batch_size=1)

    res = extract_clip_features(
        frames=frames,
        device_manager=dm_cpu,
        model_name=cfg.features.clip_model_name,
        pretrained=cfg.features.clip_pretrained,
        cache_dir=cfg.paths.models_dir / "weights" / "open_clip",
    )
    assert res.device_used == "cpu"
    assert res.embeddings.shape == (2, 512)


def test_analyse_video_cli_end_to_end_with_features(tmp_path: Path) -> None:
    ffmpeg_bin = find_executable("ffmpeg")
    assert ffmpeg_bin is not None
    mp4_path = tmp_path / "e2e.mp4"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=320x240:d=3:r=15",
        "-an",
        "-c:v",
        "mpeg4",
        str(mp4_path),
    ]
    proc_vid = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc_vid.returncode == 0, proc_vid.stderr

    cfg_path = tmp_path / "e2e_cfg.yaml"
    cfg_path.write_text(
        f"""
paths:
  cache_dir: "{(tmp_path / 'cache').as_posix()}"
video:
  sparse_interval_sec: 1.5
audio:
  whisper_model_size: "tiny"
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "e2e_out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/analyse_video.py",
            "--input",
            str(mp4_path),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out_dir),
            "--skip-candidates",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert "feature_extraction" in summary
    assert (out_dir / "visual_features_sparse.npz").exists()
    assert (out_dir / "visual_features_sparse.json").exists()

