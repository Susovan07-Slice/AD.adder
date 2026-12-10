"""Stage 3 adaptive dense sampling and candidate-only deep feature extraction."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from ml.audio_processing.acoustic_features import AcousticFeaturesResult
from ml.audio_processing.transcriber import TranscriptSegment
from ml.core.config import AppConfig
from ml.core.device import DeviceManager
from ml.core.logging import get_logger
from ml.event_detection.candidate_generator import (
    CandidateWindow,
    generate_candidate_windows,
    merge_sampling_intervals,
)
from ml.event_detection.signal_fusion import TimelinePoint, build_multimodal_timeline
from ml.feature_extraction.clip_extractor import ClipExtractionResult
from ml.feature_extraction.pipeline import FeatureExtractionArtifacts, run_feature_extraction
from ml.feature_extraction.text_features import TextFeatureResult
from ml.video_processing.frames import SampledFrame, sample_frames_in_intervals
from ml.video_processing.metadata import VideoMetadata
from ml.video_processing.scenes import SceneSegment


@dataclass(frozen=True)
class AdaptiveSamplingReport:
    """Efficiency metrics comparing coarse-to-fine sampling vs. full-video decoding."""

    total_video_frames: int
    sparse_frames_processed: int
    dense_frames_processed: int
    total_frames_processed: int
    frame_skip_ratio: float
    merged_interval_count: int
    total_dense_coverage_sec: float
    video_duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize efficiency metrics to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CandidateStageArtifacts:
    """Outputs produced by Stage 2 candidate generation and Stage 3 adaptive sampling."""

    video_id: str
    artifact_dir: str
    processing_time_sec: float
    timeline: list[TimelinePoint]
    candidates: list[CandidateWindow]
    merged_intervals: list[tuple[float, float]]
    dense_frames: list[SampledFrame]
    dense_features: FeatureExtractionArtifacts | None
    efficiency: AdaptiveSamplingReport

    def to_dict(self) -> dict[str, Any]:
        """Serialize Stage 2-3 summary to a JSON-compatible dictionary."""
        return {
            "video_id": self.video_id,
            "artifact_dir": self.artifact_dir,
            "processing_time_sec": self.processing_time_sec,
            "timeline_points": len(self.timeline),
            "candidate_count": len(self.candidates),
            "top_candidates": [c.to_dict() for c in self.candidates[:5]],
            "efficiency": self.efficiency.to_dict(),
        }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def run_candidate_generation_and_adaptive_sampling(
    video_path: Path,
    metadata: VideoMetadata,
    artifact_dir: Path,
    sparse_frames: Sequence[SampledFrame],
    sparse_visual: ClipExtractionResult,
    scenes: Sequence[SceneSegment],
    cfg: AppConfig,
    acoustic: AcousticFeaturesResult | None = None,
    text_features: TextFeatureResult | None = None,
    transcript_segments: Sequence[TranscriptSegment] | None = None,
    device_manager: DeviceManager | None = None,
    extract_dense_clip: bool = True,
    force_recompute: bool = False,
) -> CandidateStageArtifacts:
    """Run Stage 2 multimodal fusion + Stage 3 candidate-only dense CLIP extraction."""
    t0 = time.perf_counter()
    artifact_dir = artifact_dir.resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("ad_adder.candidates", log_file=artifact_dir / "analysis.log")

    timeline = build_multimodal_timeline(
        duration_sec=metadata.duration_sec,
        visual=sparse_visual,
        scenes=scenes,
        acoustic=acoustic,
        text=text_features,
        grid_step_sec=1.0,
    )

    candidates = generate_candidate_windows(
        timeline=timeline,
        duration_sec=metadata.duration_sec,
        transcript_segments=transcript_segments,
        window_pre_sec=cfg.candidates.window_pre_sec,
        window_post_sec=cfg.candidates.window_post_sec,
        merge_gap_sec=cfg.candidates.merge_gap_sec,
        top_k_candidates=cfg.candidates.top_k_candidates,
    )

    merged_intervals = merge_sampling_intervals(candidates)
    dense_frames_dir = artifact_dir / "dense_frames"
    dense_frames = sample_frames_in_intervals(
        video_path=video_path,
        output_dir=dense_frames_dir,
        intervals=merged_intervals,
        fps=metadata.fps,
        duration_sec=metadata.duration_sec,
        interval_sec=cfg.video.dense_interval_sec,
        target_height=cfg.video.target_frame_height,
    )

    dense_features: FeatureExtractionArtifacts | None = None
    if extract_dense_clip and dense_frames:
        dense_features = run_feature_extraction(
            video_id=metadata.video_id,
            artifact_dir=artifact_dir,
            frames=dense_frames,
            cfg=cfg,
            transcript_segments=None,
            device_manager=device_manager,
            tag="dense",
            force_recompute=force_recompute,
        )

    total_frames = max(1, metadata.frame_count)
    sparse_cnt = len(sparse_frames)
    dense_cnt = len(dense_frames)
    total_processed = sparse_cnt + dense_cnt
    skip_ratio = max(0.0, 1.0 - (total_processed / float(total_frames)))
    dense_cov = sum(end_s - start_s for start_s, end_s in merged_intervals)

    efficiency = AdaptiveSamplingReport(
        total_video_frames=total_frames,
        sparse_frames_processed=sparse_cnt,
        dense_frames_processed=dense_cnt,
        total_frames_processed=total_processed,
        frame_skip_ratio=round(skip_ratio, 5),
        merged_interval_count=len(merged_intervals),
        total_dense_coverage_sec=round(dense_cov, 3),
        video_duration_sec=metadata.duration_sec,
    )

    _write_json(
        artifact_dir / "candidates.json",
        {
            "video_id": metadata.video_id,
            "score_source": "stage2_heuristic",
            "candidate_count": len(candidates),
            "merged_intervals": merged_intervals,
            "candidates": [c.to_dict() for c in candidates],
        },
    )
    _write_json(artifact_dir / "adaptive_sampling_report.json", efficiency.to_dict())

    elapsed = round(time.perf_counter() - t0, 4)
    logger.info(
        "Completed Stage 2 candidate generation and Stage 3 adaptive sampling",
        extra={
            "extra_fields": {
                "video_id": metadata.video_id[:16],
                "candidates": len(candidates),
                "dense_frames": dense_cnt,
                "frame_skip_ratio": efficiency.frame_skip_ratio,
                "elapsed_sec": elapsed,
            }
        },
    )

    return CandidateStageArtifacts(
        video_id=metadata.video_id,
        artifact_dir=str(artifact_dir),
        processing_time_sec=elapsed,
        timeline=timeline,
        candidates=candidates,
        merged_intervals=merged_intervals,
        dense_frames=dense_frames,
        dense_features=dense_features,
        efficiency=efficiency,
    )

