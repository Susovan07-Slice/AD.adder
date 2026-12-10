"""Phase 5 tests for multimodal signal fusion, candidate ranking, and adaptive sampling."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ml.audio_processing.acoustic_features import AcousticFeaturesResult, AcousticWindow
from ml.audio_processing.transcriber import TranscriptSegment
from ml.core.config import load_config
from ml.core.device import DeviceManager
from ml.core.paths import find_executable
from ml.event_detection import (
    CandidateWindow,
    build_multimodal_timeline,
    generate_candidate_windows,
    merge_sampling_intervals,
    run_candidate_generation_and_adaptive_sampling,
)
from ml.feature_extraction.clip_extractor import ClipExtractionResult, FrameVisualSummary
from ml.feature_extraction.text_features import TextFeatureResult, TextSegmentSummary
from ml.video_processing import run_video_preprocessing
from ml.video_processing.scenes import SceneSegment


def _build_synthetic_stage1_signals() -> tuple[
    ClipExtractionResult,
    list[SceneSegment],
    AcousticFeaturesResult,
    TextFeatureResult,
    list[TranscriptSegment],
]:
    duration = 120.0
    frame_summaries: list[FrameVisualSummary] = []
    for idx, t in enumerate(range(0, 120, 3)):
        ant = 0.08
        rsk = 0.05
        chg = 0.04
        if 56 <= t <= 63:
            ant = 0.85
            chg = 0.35
        elif 92 <= t <= 99:
            rsk = 0.88
            ant = 0.30
        frame_summaries.append(
            FrameVisualSummary(
                frame_index=idx * 90,
                timestamp_sec=float(t),
                sampling_mode="sparse",
                top_prompt_id="unboxing_opening" if ant > 0.5 else "casual_talking",
                top_prompt_group="anticipation" if ant > 0.5 else "neutral",
                top_prompt_score=max(ant, rsk),
                anticipation_prompt_max=ant,
                reveal_prompt_max=0.10,
                risk_prompt_max=rsk,
                visual_change_delta=chg,
            )
        )

    visual = ClipExtractionResult(
        model_name="ViT-B-32",
        pretrained="mock",
        device_used="cpu",
        embedding_dim=512,
        prompt_ids=[],
        timestamps_sec=np.array([f.timestamp_sec for f in frame_summaries]),
        embeddings=np.empty((0, 512), dtype=np.float16),
        prompt_similarities=np.empty((0, 0), dtype=np.float32),
        frame_summaries=frame_summaries,
    )

    # Scene cut at 20s (silent/non-curious cut) and 65s
    scenes = [
        SceneSegment(0, 0.0, 20.0, 20.0, 0, 600),
        SceneSegment(1, 20.0, 65.0, 45.0, 600, 1950),
        SceneSegment(2, 65.0, duration, 55.0, 1950, 3600),
    ]

    acoustic_windows: list[AcousticWindow] = []
    for t in range(0, 120):
        # Silence around 20s; acoustic buildup around 58-62s
        rms = 0.01 if 17 <= t <= 23 else (0.45 if 57 <= t <= 62 else 0.12)
        buildup = 0.85 if 57 <= t <= 62 else 0.05
        acoustic_windows.append(
            AcousticWindow(
                start_sec=float(t),
                end_sec=float(t + 1),
                rms_energy=rms,
                rms_delta=0.05,
                onset_strength=0.4,
                spectral_centroid=1200.0,
                spectral_flux=0.2,
                zero_crossing_rate=0.05,
                buildup_cue=buildup,
            )
        )

    acoustic = AcousticFeaturesResult(
        has_audio=True,
        sample_rate=16000,
        duration_sec=duration,
        hop_duration_sec=1.0,
        chunk_duration_sec=30.0,
        windows=acoustic_windows,
    )

    tr_segs = [
        TranscriptSegment(
            segment_index=0,
            start_sec=57.0,
            end_sec=62.0,
            text="Wait until you see what is inside this mystery box!",
            avg_logprob=-0.2,
            no_speech_prob=0.01,
            words=[],
        ),
        TranscriptSegment(
            segment_index=1,
            start_sec=93.0,
            end_sec=98.0,
            text="Important safety warning do not touch hot metal.",
            avg_logprob=-0.2,
            no_speech_prob=0.01,
            words=[],
        ),
    ]
    txt_summaries = [
        TextSegmentSummary(
            segment_index=0,
            start_sec=57.0,
            end_sec=62.0,
            text=tr_segs[0].text,
            anticipation_sim=0.78,
            risk_sim=0.05,
            curiosity_keyword_hits=3,
            risk_keyword_hits=0,
        ),
        TextSegmentSummary(
            segment_index=1,
            start_sec=93.0,
            end_sec=98.0,
            text=tr_segs[1].text,
            anticipation_sim=0.08,
            risk_sim=0.82,
            curiosity_keyword_hits=0,
            risk_keyword_hits=2,
        ),
    ]
    text = TextFeatureResult(
        model_name="mock",
        device_used="cpu",
        embedding_dim=384,
        embeddings=np.empty((0, 384), dtype=np.float16),
        segments=txt_summaries,
    )
    return visual, scenes, acoustic, text, tr_segs


def test_signal_fusion_prefers_curiosity_over_silence_and_cuts() -> None:
    visual, scenes, acoustic, text, tr_segs = _build_synthetic_stage1_signals()
    timeline = build_multimodal_timeline(
        duration_sec=120.0,
        visual=visual,
        scenes=scenes,
        acoustic=acoustic,
        text=text,
        grid_step_sec=1.0,
    )
    assert len(timeline) == 120

    candidates = generate_candidate_windows(
        timeline=timeline,
        duration_sec=120.0,
        transcript_segments=tr_segs,
        window_pre_sec=10.0,
        window_post_sec=6.0,
        merge_gap_sec=5.0,
        top_k_candidates=5,
    )
    assert len(candidates) >= 1
    top = candidates[0]
    assert top.score_source == "stage2_heuristic"
    assert 56.0 <= top.peak_timestamp_sec <= 63.0
    assert "transcript_curiosity" in top.dominant_cues
    assert "mystery box" in top.transcript_excerpt.lower()

    # Silence/cut at 20s and safety risk at 95s must score lower than curiosity peak
    score_at_20 = timeline[20].heuristic_candidate_score
    score_at_95 = timeline[95].heuristic_candidate_score
    assert top.heuristic_score > score_at_20 * 3.0
    assert top.heuristic_score > score_at_95 * 3.0


def test_candidate_merging_and_top_k() -> None:
    cands = [
        CandidateWindow(0, 15.0, 5.0, 22.0, 0.9, "stage2_heuristic", [], {}, ""),
        CandidateWindow(1, 25.0, 18.0, 30.0, 0.8, "stage2_heuristic", [], {}, ""),
        CandidateWindow(2, 60.0, 50.0, 68.0, 0.7, "stage2_heuristic", [], {}, ""),
    ]
    merged = merge_sampling_intervals(cands)
    assert merged == [(5.0, 30.0), (50.0, 68.0)]


def test_adaptive_sampling_skips_majority_of_frames(tmp_path: Path) -> None:
    ffmpeg_bin = find_executable("ffmpeg")
    assert ffmpeg_bin is not None
    mp4_path = tmp_path / "long_test.mp4"
    # 20-second 15fps (300 frames) video
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=navy:s=320x240:d=20:r=15",
        "-an",
        "-c:v",
        "mpeg4",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    cfg = load_config()
    cfg.paths.cache_dir = tmp_path / "cache"
    cfg.video.sparse_interval_sec = 4.0
    cfg.video.dense_interval_sec = 0.75
    cfg.candidates.window_pre_sec = 2.0
    cfg.candidates.window_post_sec = 2.0
    cfg.candidates.top_k_candidates = 1

    prep = run_video_preprocessing(mp4_path, cfg)
    visual_mock = ClipExtractionResult(
        model_name="mock",
        pretrained="mock",
        device_used="cpu",
        embedding_dim=512,
        prompt_ids=[],
        timestamps_sec=np.array([f.timestamp_sec for f in prep.sparse_frames]),
        embeddings=np.zeros((len(prep.sparse_frames), 512), dtype=np.float16),
        prompt_similarities=np.zeros((len(prep.sparse_frames), 0), dtype=np.float32),
        frame_summaries=[
            FrameVisualSummary(
                frame_index=f.frame_index,
                timestamp_sec=f.timestamp_sec,
                sampling_mode="sparse",
                top_prompt_id="unboxing_opening",
                top_prompt_group="anticipation",
                top_prompt_score=0.8 if 7.0 <= f.timestamp_sec <= 9.0 else 0.1,
                anticipation_prompt_max=0.8 if 7.0 <= f.timestamp_sec <= 9.0 else 0.1,
                reveal_prompt_max=0.1,
                risk_prompt_max=0.05,
                visual_change_delta=0.2 if 7.0 <= f.timestamp_sec <= 9.0 else 0.02,
            )
            for f in prep.sparse_frames
        ],
    )

    dm = DeviceManager(requested_device="cpu")
    res = run_candidate_generation_and_adaptive_sampling(
        video_path=mp4_path,
        metadata=prep.metadata,
        artifact_dir=Path(prep.artifact_dir),
        sparse_frames=prep.sparse_frames,
        sparse_visual=visual_mock,
        scenes=prep.scenes,
        cfg=cfg,
        device_manager=dm,
        extract_dense_clip=True,
    )

    assert len(res.candidates) == 1
    assert res.efficiency.frame_skip_ratio > 0.85
    assert res.dense_features is not None
    assert (Path(prep.artifact_dir) / "candidates.json").exists()
    assert (Path(prep.artifact_dir) / "adaptive_sampling_report.json").exists()
    assert (Path(prep.artifact_dir) / "visual_features_dense.npz").exists()

    # Every dense frame must lie within the merged interval bounds
    start_b, end_b = res.merged_intervals[0]
    assert all((start_b - 0.1) <= df.timestamp_sec <= (end_b + 0.1) for df in res.dense_frames)


def test_analyse_video_cli_with_candidates(tmp_path: Path) -> None:
    ffmpeg_bin = find_executable("ffmpeg")
    assert ffmpeg_bin is not None
    mp4_path = tmp_path / "cli_cand.mp4"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=teal:s=320x240:d=6:r=15",
        "-an",
        "-c:v",
        "mpeg4",
        str(mp4_path),
    ]
    proc_vid = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc_vid.returncode == 0, proc_vid.stderr

    cfg_path = tmp_path / "cand_cfg.yaml"
    cfg_path.write_text(
        f"""
paths:
  cache_dir: "{(tmp_path / 'cache').as_posix()}"
video:
  sparse_interval_sec: 2.0
  dense_interval_sec: 0.75
audio:
  whisper_model_size: "tiny"
candidates:
  window_pre_sec: 1.5
  window_post_sec: 1.5
  top_k_candidates: 2
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_cand_out"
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
            "--skip-ranking",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert "candidate_generation" in summary
    assert summary["candidate_generation"]["candidate_count"] >= 1
    assert (out_dir / "candidates.json").exists()
    assert (out_dir / "adaptive_sampling_report.json").exists()

