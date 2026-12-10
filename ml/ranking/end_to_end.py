"""End-to-end AD.ADDER coarse-to-fine multimodal analysis and recommendation pipeline."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ml.ad_scoring import extract_opportunity_features, predict_ad_opportunity
from ml.anticipation import build_candidate_sequence, predict_event_anticipation
from ml.audio_processing import AudioProcessingArtifacts, run_audio_processing
from ml.core.config import AppConfig
from ml.core.device import DeviceManager
from ml.core.logging import get_logger
from ml.event_detection import (
    CandidateStageArtifacts,
    run_candidate_generation_and_adaptive_sampling,
)
from ml.feature_extraction import FeatureExtractionArtifacts, run_feature_extraction
from ml.interruption_risk import extract_risk_features, predict_interruption_risk
from ml.ranking.exporter import (
    attach_preview_clips,
    export_recommendations_csv,
    export_recommendations_json,
)
from ml.ranking.ranker import RankingOutput, rank_ad_recommendations
from ml.services import GeminiVideoAdvisor, LocalAdvisor, VideoUnderstandingAdvisor
from ml.video_processing import VideoPreprocessingArtifacts, run_video_preprocessing


ProgressCallback = Callable[[str, float, str], None]


@dataclass(frozen=True)
class EndToEndAnalysisResult:
    """Complete artifacts and final recommendations from Stages 1-6."""

    video_id: str
    artifact_dir: str
    total_time_sec: float
    device_used: str
    video_artifacts: VideoPreprocessingArtifacts
    audio_artifacts: AudioProcessingArtifacts
    sparse_features: FeatureExtractionArtifacts
    candidate_artifacts: CandidateStageArtifacts
    ranking: RankingOutput
    recommendations_json_path: str
    recommendations_csv_path: str
    gemini_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize end-to-end execution summary to a JSON-compatible dictionary."""
        return {
            "video_id": self.video_id,
            "artifact_dir": self.artifact_dir,
            "total_time_sec": self.total_time_sec,
            "device_used": self.device_used,
            "video": self.video_artifacts.to_dict(),
            "audio": self.audio_artifacts.to_dict(),
            "sparse_features": self.sparse_features.to_dict(),
            "candidates": self.candidate_artifacts.to_dict(),
            "ranking": self.ranking.to_dict(),
            "recommendations_json_path": self.recommendations_json_path,
            "recommendations_csv_path": self.recommendations_csv_path,
            "gemini_cost_usd": self.gemini_cost_usd,
        }


def _emit(cb: ProgressCallback | None, stage: str, progress: float, msg: str) -> None:
    if cb is not None:
        cb(stage, progress, msg)


def analyze_video_end_to_end(
    video_path: Path,
    cfg: AppConfig,
    output_dir: Path | None = None,
    force_recompute: bool = False,
    generate_previews: bool = True,
    anticipation_checkpoint: Path | None = None,
    opportunity_checkpoint: Path | None = None,
    opportunity_xgb_path: Path | None = None,
    risk_classifier_path: Path | None = None,
    advisor: VideoUnderstandingAdvisor | None = None,
    progress_callback: ProgressCallback | None = None,
) -> EndToEndAnalysisResult:
    """Run the full AD.ADDER Stages 1-6 pipeline on a local MP4/MOV video."""
    t0 = time.perf_counter()
    device_manager = DeviceManager(
        requested_device=cfg.runtime.device,
        use_mixed_precision=cfg.runtime.use_mixed_precision,
        gpu_batch_size=cfg.runtime.gpu_batch_size,
        cpu_batch_size=cfg.runtime.cpu_batch_size,
    )

    _emit(progress_callback, "stage1_video", 0.10, "Extracting metadata, audio, sparse frames, and scenes")
    video_artifacts = run_video_preprocessing(
        video_path=video_path,
        cfg=cfg,
        output_dir=output_dir,
        force_recompute=force_recompute,
    )
    artifact_dir = Path(video_artifacts.artifact_dir)
    logger = get_logger("ad_adder.pipeline", log_file=artifact_dir / "analysis.log")

    _emit(progress_callback, "stage1_audio", 0.25, "Running chunked acoustic analysis and Faster-Whisper ASR")
    audio_path = (
        Path(video_artifacts.audio.audio_path) if video_artifacts.audio.audio_path else None
    )
    audio_artifacts = run_audio_processing(
        video_id=video_artifacts.video_id,
        artifact_dir=artifact_dir,
        audio_wav_path=audio_path,
        has_audio=video_artifacts.metadata.has_audio,
        cfg=cfg,
        device_manager=device_manager,
        force_recompute=force_recompute,
    )

    _emit(progress_callback, "stage1_features", 0.42, "Extracting sparse CLIP visual and transcript embeddings")
    sparse_features = run_feature_extraction(
        video_id=video_artifacts.video_id,
        artifact_dir=artifact_dir,
        frames=video_artifacts.sparse_frames,
        cfg=cfg,
        transcript_segments=audio_artifacts.transcript.segments,
        device_manager=device_manager,
        tag="sparse",
        force_recompute=force_recompute,
    )

    _emit(progress_callback, "stage2_3_candidates", 0.60, "Generating candidates and running adaptive dense CLIP")
    candidate_artifacts = run_candidate_generation_and_adaptive_sampling(
        video_path=Path(video_artifacts.metadata.source_path),
        metadata=video_artifacts.metadata,
        artifact_dir=artifact_dir,
        sparse_frames=video_artifacts.sparse_frames,
        sparse_visual=sparse_features.visual,
        scenes=video_artifacts.scenes,
        cfg=cfg,
        acoustic=audio_artifacts.acoustic_features,
        text_features=sparse_features.text,
        transcript_segments=audio_artifacts.transcript.segments,
        device_manager=device_manager,
        extract_dense_clip=True,
        force_recompute=force_recompute,
    )

    ckpt_dir = cfg.paths.models_dir / "checkpoints"
    ant_ckpt = anticipation_checkpoint or (ckpt_dir / "model_a_anticipation.pt")
    opp_ckpt = opportunity_checkpoint or (ckpt_dir / "model_b_opportunity.pt")
    opp_xgb = opportunity_xgb_path or (ckpt_dir / "model_b_xgb.ubj")
    rsk_ckpt = risk_classifier_path or (ckpt_dir / "model_c_risk.ubj")

    candidates = candidate_artifacts.candidates
    visual_sources = [
        candidate_artifacts.dense_features.visual if candidate_artifacts.dense_features else None,
        sparse_features.visual,
    ]

    _emit(progress_callback, "stage5_models", 0.78, "Running Models A (Anticipation), B (Opportunity), C (Risk)")
    sequences = [
        build_candidate_sequence(
            candidate=c,
            visual_sources=visual_sources,
            acoustic=audio_artifacts.acoustic_features,
            text=sparse_features.text,
            seq_len=16,
        )
        for c in candidates
    ]
    anticipation_preds = predict_event_anticipation(
        candidates=candidates,
        sequences=sequences,
        video_duration_sec=video_artifacts.metadata.duration_sec,
        device_manager=device_manager,
        checkpoint_path=ant_ckpt if ant_ckpt.exists() else None,
        visual_sources=visual_sources,
    )

    opp_features = extract_opportunity_features(
        candidates=candidates,
        anticipation_preds=anticipation_preds,
        video_duration_sec=video_artifacts.metadata.duration_sec,
        visual_sources=visual_sources,
        acoustic=audio_artifacts.acoustic_features,
        text=sparse_features.text,
        scenes=video_artifacts.scenes,
    )
    opportunity_preds = predict_ad_opportunity(
        candidates=candidates,
        anticipation_preds=anticipation_preds,
        opportunity_features=opp_features,
        device_manager=device_manager,
        neural_checkpoint_path=opp_ckpt if opp_ckpt.exists() else None,
        xgb_model_path=opp_xgb if opp_xgb.exists() else None,
    )

    risk_features = extract_risk_features(
        candidates=candidates,
        anticipation_preds=anticipation_preds,
        opportunity_preds=opportunity_preds,
        visual_sources=visual_sources,
        acoustic=audio_artifacts.acoustic_features,
        text=sparse_features.text,
        transcript_segments=audio_artifacts.transcript.segments,
    )
    risk_preds = predict_interruption_risk(
        candidates=candidates,
        risk_features=risk_features,
        max_interruption_risk=cfg.ranking.max_interruption_risk,
        classifier_path=rsk_ckpt if rsk_ckpt.exists() else None,
    )

    _emit(progress_callback, "stage6_ranking", 0.90, "Applying spacing constraints, preview cutting, and export")
    ranking = rank_ad_recommendations(
        candidates=candidates,
        anticipation_preds=anticipation_preds,
        opportunity_preds=opportunity_preds,
        risk_preds=risk_preds,
        max_recommendations=cfg.ranking.max_recommendations,
        min_ad_spacing_sec=cfg.ranking.min_ad_spacing_sec,
        max_interruption_risk=cfg.ranking.max_interruption_risk,
        min_opportunity_score=cfg.ranking.min_opportunity_score,
    )

    recs = ranking.recommendations
    if generate_previews and recs:
        recs = attach_preview_clips(
            video_path=Path(video_artifacts.metadata.source_path),
            metadata=video_artifacts.metadata,
            recommendations=recs,
            previews_dir=artifact_dir / "previews",
            pre_pad_sec=cfg.video.preview_pre_pad_sec,
            post_pad_sec=cfg.video.preview_post_pad_sec,
        )

    # Optional segment-only advisor enrichment (defaults to zero-cost LocalAdvisor)
    active_advisor: VideoUnderstandingAdvisor
    if advisor is not None:
        active_advisor = advisor
    elif cfg.gemini.enabled:
        active_advisor = GeminiVideoAdvisor(cfg.gemini)
    else:
        active_advisor = LocalAdvisor()

    gemini_cost = 0.0
    cand_by_id = {c.candidate_id: c for c in candidates}
    enriched_recs = []
    for rec in recs:
        clip_path = Path(rec.preview_clip_path) if rec.preview_clip_path else Path("")
        excerpt = cand_by_id[rec.candidate_id].transcript_excerpt if rec.candidate_id in cand_by_id else ""
        try:
            if clip_path.exists():
                advice = active_advisor.describe_candidate_segment(
                    clip_path=clip_path,
                    transcript_excerpt=excerpt,
                    start_sec=rec.insertion_window_start_sec,
                    end_sec=rec.insertion_window_end_sec,
                )
                gemini_cost += advice.estimated_cost_usd
                rec = rec.with_advisor_note(f"[{advice.source}] {advice.event_summary}")
        except Exception as exc:
            logger.warning("Advisor enrichment skipped for rank %d: %s", rec.rank, exc)
        enriched_recs.append(rec)

    final_ranking = RankingOutput(
        recommendations=enriched_recs,
        rejected_candidates=ranking.rejected_candidates,
    )

    rec_json_path = export_recommendations_json(
        output_path=artifact_dir / "recommendations.json",
        metadata=video_artifacts.metadata,
        ranking=final_ranking,
        extra_summary={
            "efficiency": candidate_artifacts.efficiency.to_dict(),
            "gemini_cost_usd": round(gemini_cost, 6),
        },
    )
    rec_csv_path = export_recommendations_csv(
        output_path=artifact_dir / "recommendations.csv",
        recommendations=final_ranking.recommendations,
    )

    elapsed = round(time.perf_counter() - t0, 4)
    result = EndToEndAnalysisResult(
        video_id=video_artifacts.video_id,
        artifact_dir=str(artifact_dir),
        total_time_sec=elapsed,
        device_used=device_manager.info.device_type,
        video_artifacts=video_artifacts,
        audio_artifacts=audio_artifacts,
        sparse_features=sparse_features,
        candidate_artifacts=candidate_artifacts,
        ranking=final_ranking,
        recommendations_json_path=str(rec_json_path),
        recommendations_csv_path=str(rec_csv_path),
        gemini_cost_usd=round(gemini_cost, 6),
    )
    (artifact_dir / "analysis_summary.json").write_text(
        json.dumps(result.to_dict(), indent=2),
        encoding="utf-8",
    )

    _emit(progress_callback, "completed", 1.0, "Analysis completed")
    logger.info(
        "Completed full AD.ADDER analysis",
        extra={
            "extra_fields": {
                "video_id": video_artifacts.video_id[:16],
                "accepted": len(final_ranking.recommendations),
                "rejected": len(final_ranking.rejected_candidates),
                "total_time_sec": elapsed,
            }
        },
    )
    return result

