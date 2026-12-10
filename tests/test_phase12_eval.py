"""Phase 12 tests for ranking/localization/risk metrics, baselines, and benchmarking."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ml.audio_processing.acoustic_features import AcousticFeaturesResult, AcousticWindow
from ml.core.config import load_config
from ml.core.paths import find_executable
from ml.evaluation import (
    audio_silence_baseline,
    benchmark_video_pipeline,
    evaluate_corpus_ranking,
    evaluate_event_classification,
    evaluate_interruption_risk,
    evaluate_strategies_on_test_split,
    evaluate_timestamp_localization,
    evaluate_video_ranking,
    fixed_interval_baseline,
    scene_transition_baseline,
)
from ml.training import AnnotationRecord
from ml.video_processing.scenes import SceneSegment


def _gt(video_id: str, ins_start: float, ins_end: float, reveal: float, suit: int = 3) -> AnnotationRecord:
    return AnnotationRecord(
        video_id=video_id,
        event_category="unboxing_reveal",
        anticipation_start=max(0.0, ins_start - 3.0),
        anticipation_end=ins_end,
        reveal_timestamp=reveal,
        ideal_insertion_start=ins_start,
        ideal_insertion_end=ins_end,
        ad_suitability=suit,
        interruption_risk="low" if suit >= 2 else "high",
        event_importance=4,
        explanation="Pre-reveal pause",
        annotator_id="human_1",
        annotation_source="human",
        verified_by_human=True,
    )


def test_ranking_metrics_and_duplicate_matching_prevention() -> None:
    gt = [
        _gt("v1", 20.0, 24.0, 27.0, suit=3),
        _gt("v1", 90.0, 94.0, 97.0, suit=2),
    ]
    # Duplicate predictions both near [20, 24]: only 1 should match GT[0]
    m_dup = evaluate_video_ranking([21.0, 22.0, 92.0], gt, k_values=(1, 3), tolerance_sec=2.0)
    assert m_dup.precision_at_k[1] == 1.0
    assert m_dup.recall_at_k[1] == 0.5
    assert m_dup.precision_at_k[3] == pytest.approx(2 / 3, abs=1e-3)
    assert m_dup.recall_at_k[3] == 1.0  # Never > 1.0 despite duplicate near 21/22s
    assert 0.0 < m_dup.ndcg_at_k[3] <= 1.0

    corpus = evaluate_corpus_ranking({"v1": [21.0, 92.0]}, {"v1": gt}, k_values=(1, 2), tolerance_sec=2.0)
    assert corpus["videos_evaluated"] == 1
    assert corpus["recall_at_k"]["2"] == 1.0


def test_classification_localization_and_risk_metrics() -> None:
    cls_m = evaluate_event_classification(
        ["unboxing_reveal", "cooking_reveal", "experiment_result"],
        ["unboxing_reveal", "cooking_reveal", "mystery_reveal"],
    )
    assert cls_m["event_accuracy"] == pytest.approx(2 / 3, abs=1e-3)
    assert 0.0 < cls_m["event_macro_f1"] < 1.0

    loc_m = evaluate_timestamp_localization([10.0, 20.0, 30.0], [11.0, 18.0, 30.0])
    assert loc_m["mae_sec"] == pytest.approx(1.0)
    assert loc_m["median_abs_error_sec"] == pytest.approx(1.0)

    rsk_m = evaluate_interruption_risk([1, 1, 0, 0], [0.90, 0.70, 0.20, 0.40], threshold=0.65)
    assert rsk_m["accuracy"] == 1.0
    assert rsk_m["f1"] == 1.0
    assert rsk_m["roc_auc"] == 1.0


def test_conventional_placement_baselines() -> None:
    fixed = fixed_interval_baseline(duration_sec=500.0, interval_sec=150.0, start_offset_sec=60.0)
    assert fixed == [60.0, 210.0, 360.0]

    scenes = [
        SceneSegment(0, 0.0, 25.0, 25.0, 0, 750),
        SceneSegment(1, 25.0, 40.0, 15.0, 750, 1200),
        SceneSegment(2, 40.0, 230.0, 190.0, 1200, 6900),
    ]
    scene_pts = scene_transition_baseline(scenes, min_spacing_sec=100.0)
    assert scene_pts == [25.0]  # 40s filtered by 100s spacing

    acoustic = AcousticFeaturesResult(
        has_audio=True,
        sample_rate=16000,
        duration_sec=10.0,
        hop_duration_sec=1.0,
        chunk_duration_sec=10.0,
        windows=[
            AcousticWindow(0.0, 1.0, 0.50, 0.0, 0.1, 500.0, 0.1, 0.05, 0.2),
            AcousticWindow(1.0, 2.0, 0.02, 0.0, 0.0, 200.0, 0.0, 0.01, 0.0),
            AcousticWindow(2.0, 3.0, 0.40, 0.0, 0.1, 500.0, 0.1, 0.05, 0.2),
        ],
    )
    silence_pts = audio_silence_baseline(acoustic, min_spacing_sec=5.0)
    assert silence_pts == [1.5]


def test_live_benchmark_strategy_comparison_and_cli(tmp_path: Path) -> None:
    ffmpeg_bin = find_executable("ffmpeg")
    assert ffmpeg_bin is not None
    mp4_path = tmp_path / "bench.mp4"
    proc_vid = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=320x240:d=5:r=15",
            "-an",
            "-c:v",
            "mpeg4",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_vid.returncode == 0, proc_vid.stderr

    cfg = load_config()
    cfg.paths.cache_dir = tmp_path / "cache"
    cfg.video.sparse_interval_sec = 2.0
    cfg.video.dense_interval_sec = 0.75
    cfg.audio.whisper_model_size = "tiny"
    cfg.candidates.window_pre_sec = 1.5
    cfg.candidates.window_post_sec = 1.5
    cfg.ranking.min_opportunity_score = 0.0
    cfg.ranking.min_ad_spacing_sec = 2.0

    light = benchmark_video_pipeline(mp4_path, cfg, mode="lightweight_stage1")
    full = benchmark_video_pipeline(mp4_path, cfg, mode="coarse_to_fine")
    assert light.wall_time_sec > 0.0
    assert full.wall_time_sec > 0.0
    assert full.frame_skip_ratio > 0.5
    assert full.estimated_api_cost_usd == 0.0

    gt_records = [_gt("vid_bench", 1.0, 3.0, 4.0, suit=3)]
    comparison = evaluate_strategies_on_test_split(
        test_records=gt_records,
        video_paths_by_id={"vid_bench": mp4_path},
        cfg=cfg,
        k_values=(1, 3),
        tolerance_sec=2.0,
    )
    assert set(comparison.keys()) == {
        "fixed_interval",
        "scene_transition",
        "audio_silence",
        "rule_anticipation",
        "ad_adder",
    }

    # CLI test
    cfg_path = tmp_path / "eval_cfg.yaml"
    cfg_path.write_text(
        f"""
paths:
  cache_dir: "{(tmp_path / 'cli_cache').as_posix()}"
video:
  sparse_interval_sec: 2.0
  dense_interval_sec: 0.75
audio:
  whisper_model_size: "tiny"
candidates:
  window_pre_sec: 1.5
  window_post_sec: 1.5
ranking:
  min_opportunity_score: 0.0
  min_ad_spacing_sec: 2.0
""",
        encoding="utf-8",
    )
    out_json = tmp_path / "eval_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_evaluation.py",
            "--benchmark-video",
            str(mp4_path),
            "--config",
            str(cfg_path),
            "--out-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.exists()
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert "runtime_benchmark" in rep
    assert "coarse_to_fine" in rep["runtime_benchmark"]

