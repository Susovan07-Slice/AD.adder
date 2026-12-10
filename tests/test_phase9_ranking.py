"""Phase 9 tests for Final Ranking Engine, exporters, Gemini advisor guards, and E2E pipeline."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ml.ad_scoring.predictor import AdOpportunityPrediction
from ml.anticipation.predictor import AnticipationPrediction
from ml.core.config import GeminiConfig, load_config
from ml.core.exceptions import ExternalServiceError
from ml.core.paths import find_executable
from ml.event_detection.candidate_generator import CandidateWindow
from ml.interruption_risk.predictor import InterruptionRiskPrediction
from ml.ranking import (
    analyze_video_end_to_end,
    attach_preview_clips,
    export_recommendations_csv,
    export_recommendations_json,
    rank_ad_recommendations,
)
from ml.services import GeminiVideoAdvisor
from ml.video_processing.metadata import VideoMetadata


def test_ranker_enforces_risk_opportunity_and_spacing_constraints() -> None:
    cands = [
        CandidateWindow(0, 40.0, 30.0, 48.0, 0.90, "stage2_heuristic", ["visual_anticipation"], {}, "Open box"),
        CandidateWindow(1, 90.0, 80.0, 98.0, 0.85, "stage2_heuristic", ["transcript_curiosity"], {}, "Wait for it"),
        CandidateWindow(2, 260.0, 250.0, 268.0, 0.92, "stage2_heuristic", ["visual_anticipation"], {}, "Warning hazard"),
        CandidateWindow(3, 300.0, 290.0, 308.0, 0.80, "stage2_heuristic", ["visual_anticipation"], {}, "Cut cake"),
        CandidateWindow(4, 480.0, 470.0, 488.0, 0.25, "stage2_heuristic", ["baseline_multimodal"], {}, "Idle"),
    ]
    ants = [
        AnticipationPrediction(0, "unboxing_reveal", 0.90, 44.0, 0.90, {}, "baseline_heuristic"),
        AnticipationPrediction(1, "mystery_reveal", 0.85, 94.0, 0.85, {}, "baseline_heuristic"),
        AnticipationPrediction(2, "experiment_result", 0.92, 264.0, 0.92, {}, "baseline_heuristic"),
        AnticipationPrediction(3, "cooking_reveal", 0.82, 304.0, 0.82, {}, "baseline_heuristic"),
        AnticipationPrediction(4, "no_upcoming_event", 0.20, 484.0, 0.20, {}, "baseline_heuristic"),
    ]
    opps = [
        AdOpportunityPrediction(0, 0.88, "prime_pre_reveal", 40.0, (37.0, 42.0), 4.0, "rule_baseline"),
        AdOpportunityPrediction(1, 0.82, "prime_pre_reveal", 90.0, (87.0, 92.0), 4.0, "rule_baseline"),
        AdOpportunityPrediction(2, 0.95, "prime_pre_reveal", 260.0, (257.0, 262.0), 4.0, "rule_baseline"),
        AdOpportunityPrediction(3, 0.78, "prime_pre_reveal", 300.0, (297.0, 302.0), 4.0, "rule_baseline"),
        AdOpportunityPrediction(4, 0.20, "low_suitability", 480.0, (477.0, 482.0), 4.0, "rule_baseline"),
    ]
    risks = [
        InterruptionRiskPrediction(0, 40.0, 0.10, "safe", False, "Safe pre-reveal.", "rule_risk_baseline"),
        InterruptionRiskPrediction(1, 90.0, 0.12, "safe", False, "Safe pre-reveal.", "rule_risk_baseline"),
        InterruptionRiskPrediction(2, 260.0, 0.85, "safety_critical", True, "REJECTED: safety warning.", "rule_risk_baseline"),
        InterruptionRiskPrediction(3, 300.0, 0.15, "safe", False, "Safe pre-reveal.", "rule_risk_baseline"),
        InterruptionRiskPrediction(4, 480.0, 0.10, "safe", False, "Safe.", "rule_risk_baseline"),
    ]

    out = rank_ad_recommendations(
        candidates=cands,
        anticipation_preds=ants,
        opportunity_preds=opps,
        risk_preds=risks,
        max_recommendations=5,
        min_ad_spacing_sec=180.0,
        max_interruption_risk=0.65,
        min_opportunity_score=0.35,
    )

    accepted_ids = [r.candidate_id for r in out.recommendations]
    # Candidate 2 rejected for high risk; Candidate 4 rejected for low opportunity;
    # Candidate 1 (90s) conflicts with Candidate 0 (40s) under 180s spacing;
    # Candidate 3 (300s) is >180s from 40s so accepted at rank 2.
    assert accepted_ids == [0, 3]
    assert [r.rank for r in out.recommendations] == [1, 2]
    assert out.recommendations[0].model_provenance["opportunity_model"] == "rule_baseline"
    assert "44.0s" in out.recommendations[0].explanation

    reasons = {r.candidate_id: r.rejection_reason for r in out.rejected_candidates}
    assert reasons[2] == "high_interruption_risk"
    assert reasons[4] == "below_min_opportunity"
    assert reasons[1] == "spacing_or_overlap_constraint"


def test_exporters_and_preview_clip_attachment(tmp_path: Path) -> None:
    ffmpeg_bin = find_executable("ffmpeg")
    assert ffmpeg_bin is not None
    mp4_path = tmp_path / "export_src.mp4"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=purple:s=320x240:d=8:r=15",
            "-an",
            "-c:v",
            "mpeg4",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    meta = VideoMetadata(
        video_id="vid_exp",
        source_path=str(mp4_path),
        filename=mp4_path.name,
        extension=".mp4",
        file_size_bytes=mp4_path.stat().st_size,
        duration_sec=8.0,
        fps=15.0,
        frame_count=120,
        width=320,
        height=240,
        video_codec="mpeg4",
        has_audio=False,
        audio_codec=None,
        audio_sample_rate=None,
        audio_channels=None,
    )
    ranking = rank_ad_recommendations(
        candidates=[CandidateWindow(0, 4.0, 1.0, 7.0, 0.8, "stage2_heuristic", ["visual_anticipation"], {}, "")],
        anticipation_preds=[AnticipationPrediction(0, "unboxing_reveal", 0.8, 6.0, 0.8, {}, "baseline_heuristic")],
        opportunity_preds=[AdOpportunityPrediction(0, 0.8, "prime_pre_reveal", 4.0, (2.0, 5.5), 2.0, "rule_baseline")],
        risk_preds=[InterruptionRiskPrediction(0, 4.0, 0.1, "safe", False, "Safe.", "rule_risk_baseline")],
        min_ad_spacing_sec=10.0,
    )
    recs = attach_preview_clips(mp4_path, meta, ranking.recommendations, tmp_path / "previews", pre_pad_sec=1.5, post_pad_sec=1.5)
    assert len(recs) == 1
    assert recs[0].preview_clip_path is not None and Path(recs[0].preview_clip_path).exists()

    json_p = export_recommendations_json(tmp_path / "out" / "recommendations.json", meta, ranking)
    csv_p = export_recommendations_csv(tmp_path / "out" / "recommendations.csv", recs)
    assert json.loads(json_p.read_text(encoding="utf-8"))["recommendation_count"] == 1
    with csv_p.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["predicted_event"] == "unboxing_reveal"


def test_gemini_advisor_disabled_and_budget_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clip = tmp_path / "seg.mp4"
    clip.write_bytes(b"mp4-bytes")

    # Disabled by default -> rejects calls
    disabled_adv = GeminiVideoAdvisor(GeminiConfig(enabled=False))
    with pytest.raises(ExternalServiceError):
        disabled_adv.describe_candidate_segment(clip, "hi", 0.0, 10.0)

    deleted_files: list[str] = []

    class FakeClient:
        class files:
            @staticmethod
            def upload(file: str):
                return SimpleNamespace(name="files/temp-123")

            @staticmethod
            def delete(name: str):
                deleted_files.append(name)

        class models:
            @staticmethod
            def generate_content(model: str, contents):
                return SimpleNamespace(
                    text='{"event_summary": "Box opening", "curiosity_cue": "high", "suggested_risk_note": "low"}',
                    usage_metadata=SimpleNamespace(prompt_token_count=1000, candidates_token_count=100),
                )

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    adv = GeminiVideoAdvisor(
        GeminiConfig(enabled=True, max_clips_per_video=1, max_clip_duration_sec=15.0),
        client_factory=lambda _key: FakeClient(),
    )

    # Duration exceeding cap rejected
    with pytest.raises(ExternalServiceError):
        adv.describe_candidate_segment(clip, "too long", 0.0, 25.0)

    # Valid segment call succeeds, tracks cost, and deletes uploaded temp file
    advice = adv.describe_candidate_segment(clip, "Opening package", 5.0, 15.0)
    assert advice.event_summary == "Box opening"
    assert advice.estimated_cost_usd > 0.0
    assert deleted_files == ["files/temp-123"]

    # Second call exceeds max_clips_per_video=1
    with pytest.raises(ExternalServiceError):
        adv.describe_candidate_segment(clip, "Second call", 20.0, 30.0)


def test_end_to_end_pipeline_and_cli(tmp_path: Path) -> None:
    ffmpeg_bin = find_executable("ffmpeg")
    assert ffmpeg_bin is not None
    mp4_path = tmp_path / "e2e_full.mp4"
    proc_vid = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=orange:s=320x240:d=6:r=15",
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
    cfg.ranking.min_opportunity_score = 0.0  # Allow neutral synthetic fixture to emit recommendation
    cfg.ranking.min_ad_spacing_sec = 2.0

    stages_seen: list[str] = []
    res = analyze_video_end_to_end(
        video_path=mp4_path,
        cfg=cfg,
        output_dir=tmp_path / "e2e_artifacts",
        generate_previews=True,
        progress_callback=lambda stage, _pct, _msg: stages_seen.append(stage),
    )
    assert "completed" in stages_seen
    assert Path(res.recommendations_json_path).exists()
    assert Path(res.recommendations_csv_path).exists()
    assert (Path(res.artifact_dir) / "analysis_summary.json").exists()
    assert res.gemini_cost_usd == 0.0

    # Also test full CLI execution without --skip-* flags
    cfg_path = tmp_path / "full_cfg.yaml"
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
    cli_out = tmp_path / "cli_full_out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/analyse_video.py",
            "--input",
            str(mp4_path),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(cli_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert "ranking" in payload
    assert (cli_out / "recommendations.json").exists()
    assert (cli_out / "recommendations.csv").exists()

