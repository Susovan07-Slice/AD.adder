"""Multimodal feature extraction orchestrator with stage-tagged disk caching."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ml.audio_processing.transcriber import TranscriptSegment
from ml.core.config import AppConfig
from ml.core.device import DeviceManager
from ml.core.logging import get_logger
from ml.core.paths import compute_config_hash
from ml.feature_extraction.clip_extractor import (
    ClipExtractionResult,
    FrameVisualSummary,
    extract_clip_features,
)
from ml.feature_extraction.text_features import (
    TextFeatureResult,
    TextSegmentSummary,
    extract_transcript_features,
)
from ml.video_processing.frames import SampledFrame


@dataclass(frozen=True)
class FeatureExtractionArtifacts:
    """Cached or freshly extracted visual CLIP + transcript semantic features."""

    video_id: str
    tag: str
    artifact_dir: str
    cache_hit: bool
    processing_time_sec: float
    visual: ClipExtractionResult
    text: TextFeatureResult | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize feature extraction summary to a JSON-compatible dictionary."""
        return {
            "video_id": self.video_id,
            "tag": self.tag,
            "artifact_dir": self.artifact_dir,
            "cache_hit": self.cache_hit,
            "processing_time_sec": self.processing_time_sec,
            "visual_frame_count": len(self.visual.frame_summaries),
            "visual_embedding_dim": self.visual.embedding_dim,
            "visual_device": self.visual.device_used,
            "text_segment_count": len(self.text.segments) if self.text else 0,
            "text_embedding_dim": self.text.embedding_dim if self.text else 0,
        }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def run_feature_extraction(
    video_id: str,
    artifact_dir: Path,
    frames: Sequence[SampledFrame],
    cfg: AppConfig,
    transcript_segments: Sequence[TranscriptSegment] | None = None,
    device_manager: DeviceManager | None = None,
    tag: str = "sparse",
    force_recompute: bool = False,
) -> FeatureExtractionArtifacts:
    """Extract and cache CLIP visual features (and optional transcript features).

    ``tag`` distinguishes Stage 1 ``sparse`` features from Stage 3 ``dense``
    candidate-window features so caches never overwrite each other.
    """
    t0 = time.perf_counter()
    artifact_dir = artifact_dir.resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger("ad_adder.feature_extraction", log_file=artifact_dir / "analysis.log")
    dm = device_manager or DeviceManager(
        requested_device=cfg.runtime.device,
        use_mixed_precision=cfg.runtime.use_mixed_precision,
        gpu_batch_size=cfg.runtime.gpu_batch_size,
        cpu_batch_size=cfg.runtime.cpu_batch_size,
    )

    frame_signature = [(f.frame_index, f.timestamp_sec) for f in frames]
    seg_signature = (
        [(s.segment_index, s.start_sec, s.end_sec, s.text) for s in transcript_segments]
        if transcript_segments is not None
        else None
    )
    feat_cfg = {
        "tag": tag,
        "clip_model_name": cfg.features.clip_model_name,
        "clip_pretrained": cfg.features.clip_pretrained,
        "text_encoder_name": cfg.features.text_encoder_name,
        "frames": frame_signature,
        "segments": seg_signature,
    }
    cfg_hash = compute_config_hash(feat_cfg)

    manifest_path = artifact_dir / f"features_{tag}_manifest.json"
    vis_json_path = artifact_dir / f"visual_features_{tag}.json"
    vis_npz_path = artifact_dir / f"visual_features_{tag}.npz"
    txt_json_path = artifact_dir / "text_features.json"
    txt_npz_path = artifact_dir / "text_features.npz"

    if (
        cfg.features.enable_feature_cache
        and not force_recompute
        and manifest_path.exists()
        and vis_json_path.exists()
        and vis_npz_path.exists()
    ):
        manifest = _read_json(manifest_path)
        text_ready = (transcript_segments is None) or (
            txt_json_path.exists() and txt_npz_path.exists()
        )
        if manifest.get("video_id") == video_id and manifest.get("config_hash") == cfg_hash and text_ready:
            vis_meta = _read_json(vis_json_path)
            vis_arrays = np.load(vis_npz_path)
            visual = ClipExtractionResult(
                model_name=vis_meta["model_name"],
                pretrained=vis_meta["pretrained"],
                device_used=vis_meta["device_used"],
                embedding_dim=vis_meta["embedding_dim"],
                prompt_ids=vis_meta["prompt_ids"],
                timestamps_sec=vis_arrays["timestamps_sec"],
                embeddings=vis_arrays["embeddings"],
                prompt_similarities=vis_arrays["prompt_similarities"],
                frame_summaries=[FrameVisualSummary(**item) for item in vis_meta["frames"]],
            )
            text_res: TextFeatureResult | None = None
            if transcript_segments is not None:
                txt_meta = _read_json(txt_json_path)
                txt_arrays = np.load(txt_npz_path)
                text_res = TextFeatureResult(
                    model_name=txt_meta["model_name"],
                    device_used=txt_meta["device_used"],
                    embedding_dim=txt_meta["embedding_dim"],
                    embeddings=txt_arrays["embeddings"],
                    segments=[TextSegmentSummary(**item) for item in txt_meta["segments"]],
                )

            elapsed = round(time.perf_counter() - t0, 4)
            logger.info(
                "Loaded cached multimodal features",
                extra={"extra_fields": {"video_id": video_id[:16], "tag": tag, "elapsed_sec": elapsed}},
            )
            return FeatureExtractionArtifacts(
                video_id=video_id,
                tag=tag,
                artifact_dir=str(artifact_dir),
                cache_hit=True,
                processing_time_sec=elapsed,
                visual=visual,
                text=text_res,
            )

    logger.info(
        "Extracting Phase 4 visual and semantic features",
        extra={"extra_fields": {"video_id": video_id[:16], "tag": tag, "frames": len(frames)}},
    )

    clip_cache_dir = cfg.paths.models_dir / "weights" / "open_clip"
    visual = extract_clip_features(
        frames=frames,
        device_manager=dm,
        model_name=cfg.features.clip_model_name,
        pretrained=cfg.features.clip_pretrained,
        cache_dir=clip_cache_dir,
    )
    _write_json(vis_json_path, visual.to_summary_dict())
    np.savez_compressed(
        vis_npz_path,
        timestamps_sec=visual.timestamps_sec,
        embeddings=visual.embeddings,
        prompt_similarities=visual.prompt_similarities,
    )

    text_res = None
    if transcript_segments is not None:
        text_cache_dir = cfg.paths.models_dir / "weights" / "sentence_transformers"
        text_res = extract_transcript_features(
            segments=transcript_segments,
            device_manager=dm,
            model_name=cfg.features.text_encoder_name,
            cache_dir=text_cache_dir,
        )
        _write_json(txt_json_path, text_res.to_summary_dict())
        np.savez_compressed(txt_npz_path, embeddings=text_res.embeddings)

    _write_json(
        manifest_path,
        {
            "video_id": video_id,
            "tag": tag,
            "config_hash": cfg_hash,
        },
    )

    elapsed = round(time.perf_counter() - t0, 4)
    logger.info(
        "Completed Phase 4 feature extraction",
        extra={
            "extra_fields": {
                "video_id": video_id[:16],
                "tag": tag,
                "elapsed_sec": elapsed,
                "visual_frames": len(visual.frame_summaries),
                "text_segments": len(text_res.segments) if text_res else 0,
            }
        },
    )

    return FeatureExtractionArtifacts(
        video_id=video_id,
        tag=tag,
        artifact_dir=str(artifact_dir),
        cache_hit=False,
        processing_time_sec=elapsed,
        visual=visual,
        text=text_res,
    )

