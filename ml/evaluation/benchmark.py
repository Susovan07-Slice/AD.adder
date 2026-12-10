"""Runtime, GPU VRAM, and head-to-head strategy benchmarking for AD.ADDER."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ml.audio_processing import run_audio_processing
from ml.core.config import AppConfig
from ml.core.device import DeviceManager
from ml.evaluation.baselines import (
    audio_silence_baseline,
    fixed_interval_baseline,
    scene_transition_baseline,
)
from ml.evaluation.metrics import evaluate_corpus_ranking
from ml.feature_extraction import run_feature_extraction
from ml.ranking import analyze_video_end_to_end
from ml.training.annotations import AnnotationRecord
from ml.video_processing import run_video_preprocessing


@dataclass(frozen=True)
class RuntimeBenchmarkReport:
    """Measured latency, VRAM, frame-skip efficiency, and API cost for one run."""

    mode: str
    video_filename: str
    duration_sec: float
    device_used: str
    wall_time_sec: float
    sec_per_video_min: float
    peak_vram_mb: float
    frames_processed: int
    total_video_frames: int
    frame_skip_ratio: float
    estimated_api_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark report to a JSON-compatible dictionary."""
        return asdict(self)


def benchmark_video_pipeline(
    video_path: Path,
    cfg: AppConfig,
    mode: str = "coarse_to_fine",
    output_dir: Path | None = None,
    force_recompute: bool = True,
) -> RuntimeBenchmarkReport:
    """Profile actual processing speed, peak GPU VRAM, and frame savings on a video.

    Supports comparing ``coarse_to_fine`` (full Stages 1-6) against
    ``lightweight_stage1`` (sparse video + audio + sparse CLIP only).
    """
    dm = DeviceManager(
        requested_device=cfg.runtime.device,
        use_mixed_precision=cfg.runtime.use_mixed_precision,
        gpu_batch_size=cfg.runtime.gpu_batch_size,
        cpu_batch_size=cfg.runtime.cpu_batch_size,
    )
    if dm.info.device_type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)

    t0 = time.perf_counter()
    if mode == "coarse_to_fine":
        res = analyze_video_end_to_end(
            video_path=video_path,
            cfg=cfg,
            output_dir=output_dir,
            force_recompute=force_recompute,
            generate_previews=False,
        )
        duration_sec = res.video_artifacts.metadata.duration_sec
        frames_processed = res.candidate_artifacts.efficiency.total_frames_processed
        total_frames = res.candidate_artifacts.efficiency.total_video_frames
        skip_ratio = res.candidate_artifacts.efficiency.frame_skip_ratio
        api_cost = res.gemini_cost_usd
    elif mode == "lightweight_stage1":
        v_art = run_video_preprocessing(
            video_path=video_path,
            cfg=cfg,
            output_dir=output_dir,
            force_recompute=force_recompute,
        )
        a_path = Path(v_art.audio.audio_path) if v_art.audio.audio_path else None
        a_art = run_audio_processing(
            video_id=v_art.video_id,
            artifact_dir=Path(v_art.artifact_dir),
            audio_wav_path=a_path,
            has_audio=v_art.metadata.has_audio,
            cfg=cfg,
            device_manager=dm,
            force_recompute=force_recompute,
        )
        run_feature_extraction(
            video_id=v_art.video_id,
            artifact_dir=Path(v_art.artifact_dir),
            frames=v_art.sparse_frames,
            cfg=cfg,
            transcript_segments=a_art.transcript.segments,
            device_manager=dm,
            tag="sparse",
            force_recompute=force_recompute,
        )
        duration_sec = v_art.metadata.duration_sec
        frames_processed = len(v_art.sparse_frames)
        total_frames = max(1, v_art.metadata.frame_count)
        skip_ratio = round(max(0.0, 1.0 - frames_processed / float(total_frames)), 5)
        api_cost = 0.0
    else:
        raise ValueError(f"Unsupported benchmark mode '{mode}'. Use 'coarse_to_fine' or 'lightweight_stage1'.")

    wall_time = round(time.perf_counter() - t0, 4)
    video_minutes = max(1e-4, duration_sec / 60.0)
    sec_per_min = round(wall_time / video_minutes, 4)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
        if dm.info.device_type == "cuda"
        else 0.0
    )

    return RuntimeBenchmarkReport(
        mode=mode,
        video_filename=video_path.name,
        duration_sec=duration_sec,
        device_used=dm.info.device_type,
        wall_time_sec=wall_time,
        sec_per_video_min=sec_per_min,
        peak_vram_mb=peak_vram_mb,
        frames_processed=frames_processed,
        total_video_frames=total_frames,
        frame_skip_ratio=skip_ratio,
        estimated_api_cost_usd=api_cost,
    )


def evaluate_strategies_on_test_split(
    test_records: Sequence[AnnotationRecord],
    video_paths_by_id: Mapping[str, Path],
    cfg: AppConfig,
    k_values: Sequence[int] = (1, 3, 5),
    tolerance_sec: float = 3.0,
    anticipation_checkpoint: Path | None = None,
    opportunity_checkpoint: Path | None = None,
    opportunity_xgb_path: Path | None = None,
    risk_classifier_path: Path | None = None,
) -> dict[str, Any]:
    """Compare Fixed, Scene, Audio, Rule-Anticipation, and AD.ADDER on verified test videos."""
    gt_by_video: dict[str, list[AnnotationRecord]] = {}
    for rec in test_records:
        if not rec.verified_by_human:
            raise ValueError("Evaluation requires strictly human-verified annotations.")
        gt_by_video.setdefault(rec.video_id, []).append(rec)

    preds_fixed: dict[str, list[float]] = {}
    preds_scene: dict[str, list[float]] = {}
    preds_audio: dict[str, list[float]] = {}
    preds_rule: dict[str, list[float]] = {}
    preds_adder: dict[str, list[float]] = {}

    for vid in sorted(gt_by_video.keys()):
        vpath = video_paths_by_id.get(vid)
        if vpath is None or not vpath.exists():
            raise FileNotFoundError(f"Video file missing for test video_id '{vid}'.")

        # Run rule-based anticipation pass (forcing no trained checkpoints)
        missing_sentinel = Path("__no_checkpoint_rule_only__")
        rule_res = analyze_video_end_to_end(
            video_path=vpath,
            cfg=cfg,
            generate_previews=False,
            anticipation_checkpoint=missing_sentinel,
            opportunity_checkpoint=missing_sentinel,
            opportunity_xgb_path=missing_sentinel,
            risk_classifier_path=missing_sentinel,
        )
        preds_rule[vid] = [r.recommended_timestamp_sec for r in rule_res.ranking.recommendations]

        duration = rule_res.video_artifacts.metadata.duration_sec
        preds_fixed[vid] = fixed_interval_baseline(
            duration_sec=duration,
            interval_sec=max(10.0, cfg.ranking.min_ad_spacing_sec),
            start_offset_sec=min(60.0, 0.25 * duration),
            max_recommendations=cfg.ranking.max_recommendations,
        )
        preds_scene[vid] = scene_transition_baseline(
            scenes=rule_res.video_artifacts.scenes,
            min_spacing_sec=cfg.ranking.min_ad_spacing_sec,
            max_recommendations=cfg.ranking.max_recommendations,
        )
        preds_audio[vid] = audio_silence_baseline(
            acoustic=rule_res.audio_artifacts.acoustic_features,
            min_spacing_sec=cfg.ranking.min_ad_spacing_sec,
            max_recommendations=cfg.ranking.max_recommendations,
        )

        # Full AD.ADDER pass (using trained checkpoints if provided/discovered)
        adder_res = analyze_video_end_to_end(
            video_path=vpath,
            cfg=cfg,
            generate_previews=False,
            anticipation_checkpoint=anticipation_checkpoint,
            opportunity_checkpoint=opportunity_checkpoint,
            opportunity_xgb_path=opportunity_xgb_path,
            risk_classifier_path=risk_classifier_path,
        )
        preds_adder[vid] = [r.recommended_timestamp_sec for r in adder_res.ranking.recommendations]

    return {
        "fixed_interval": evaluate_corpus_ranking(preds_fixed, gt_by_video, k_values, tolerance_sec),
        "scene_transition": evaluate_corpus_ranking(preds_scene, gt_by_video, k_values, tolerance_sec),
        "audio_silence": evaluate_corpus_ranking(preds_audio, gt_by_video, k_values, tolerance_sec),
        "rule_anticipation": evaluate_corpus_ranking(preds_rule, gt_by_video, k_values, tolerance_sec),
        "ad_adder": evaluate_corpus_ranking(preds_adder, gt_by_video, k_values, tolerance_sec),
    }

