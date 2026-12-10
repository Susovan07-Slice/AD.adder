"""Export utilities for JSON/CSV recommendations and preview clip cutting."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from ml.ranking.ranker import RankedAdRecommendation, RankingOutput
from ml.video_processing.clips import export_preview_clip
from ml.video_processing.metadata import VideoMetadata


CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "candidate_id",
    "recommended_timestamp_sec",
    "insertion_window_start_sec",
    "insertion_window_end_sec",
    "estimated_reveal_sec",
    "reveal_proximity_sec",
    "predicted_event",
    "event_probability",
    "anticipation_score",
    "opportunity_probability",
    "opportunity_category",
    "interruption_risk_score",
    "interruption_risk_category",
    "final_opportunity_score",
    "preview_clip_path",
    "explanation",
)


def attach_preview_clips(
    video_path: Path,
    metadata: VideoMetadata,
    recommendations: Sequence[RankedAdRecommendation],
    previews_dir: Path,
    pre_pad_sec: float = 8.0,
    post_pad_sec: float = 8.0,
) -> list[RankedAdRecommendation]:
    """Generate non-destructive preview MP4 clips around each accepted recommendation."""
    if not recommendations:
        return []
    previews_dir.mkdir(parents=True, exist_ok=True)
    updated: list[RankedAdRecommendation] = []
    for rec in recommendations:
        clip_name = f"rec_{rec.rank:02d}_t{rec.recommended_timestamp_sec:.1f}s.mp4"
        clip_res = export_preview_clip(
            video_path=video_path,
            output_clip_path=previews_dir / clip_name,
            center_sec=rec.recommended_timestamp_sec,
            video_duration_sec=metadata.duration_sec,
            pre_pad_sec=pre_pad_sec,
            post_pad_sec=post_pad_sec,
            has_audio=metadata.has_audio,
        )
        updated.append(rec.with_preview_clip(clip_res.clip_path))
    return updated


def export_recommendations_json(
    output_path: Path,
    metadata: VideoMetadata,
    ranking: RankingOutput,
    extra_summary: dict[str, Any] | None = None,
) -> Path:
    """Write structured JSON recommendations and audit diagnostics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "video_id": metadata.video_id,
        "filename": metadata.filename,
        "duration_sec": metadata.duration_sec,
        **ranking.to_dict(),
    }
    if extra_summary:
        payload["pipeline_summary"] = extra_summary
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def export_recommendations_csv(
    output_path: Path,
    recommendations: Sequence[RankedAdRecommendation],
) -> Path:
    """Write ranked recommendations to a flat CSV file for downstream review."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for rec in recommendations:
            row = rec.to_dict()
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})
    return output_path

