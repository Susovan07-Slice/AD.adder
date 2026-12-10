"""Stage 2 candidate window generation, merging, and Stage 4 lightweight pre-ranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from ml.audio_processing.transcriber import TranscriptSegment
from ml.event_detection.signal_fusion import TimelinePoint


@dataclass(frozen=True)
class CandidateWindow:
    """Shortlisted candidate interval anchored to the original video timeline."""

    candidate_id: int
    peak_timestamp_sec: float
    window_start_sec: float
    window_end_sec: float
    heuristic_score: float
    score_source: str
    dominant_cues: list[str]
    signal_breakdown: dict[str, float]
    transcript_excerpt: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate window to a JSON-compatible dictionary."""
        return asdict(self)


def _extract_transcript_excerpt(
    segments: Sequence[TranscriptSegment],
    start_sec: float,
    end_sec: float,
) -> str:
    texts = [
        seg.text
        for seg in segments
        if seg.end_sec >= start_sec and seg.start_sec <= end_sec and seg.text.strip()
    ]
    return " ".join(texts).strip()


def _identify_dominant_cues(pt: TimelinePoint) -> list[str]:
    cues: list[str] = []
    if pt.text_anticipation >= 0.25 or pt.curiosity_hits > 0:
        cues.append("transcript_curiosity")
    if pt.visual_anticipation >= 0.20:
        cues.append("visual_anticipation")
    if pt.audio_buildup >= 0.25:
        cues.append("audio_buildup")
    if pt.visual_change >= 0.25:
        cues.append("visual_transition")
    if pt.scene_proximity >= 0.50:
        cues.append("scene_proximity")
    return cues or ["baseline_multimodal"]


def generate_candidate_windows(
    timeline: Sequence[TimelinePoint],
    duration_sec: float,
    transcript_segments: Sequence[TranscriptSegment] | None = None,
    window_pre_sec: float = 12.0,
    window_post_sec: float = 8.0,
    merge_gap_sec: float = 4.0,
    top_k_candidates: int = 15,
    min_score_threshold: float = 0.08,
) -> list[CandidateWindow]:
    """Select, merge, and pre-rank Top-K candidate windows from Stage 2 timeline."""
    if not timeline or duration_sec <= 0.0 or top_k_candidates <= 0:
        return []

    n = len(timeline)
    scores = [pt.heuristic_candidate_score for pt in timeline]

    # Collect local maxima above threshold (plus endpoints if strictly highest locally)
    peak_indices: list[int] = []
    for i in range(n):
        left = scores[i - 1] if i > 0 else -1.0
        right = scores[i + 1] if i < n - 1 else -1.0
        if scores[i] >= left and scores[i] >= right and scores[i] >= min_score_threshold:
            peak_indices.append(i)

    # Fallback: if flat/short video yields no strict thresholded peaks, pick top point
    if not peak_indices:
        best_idx = max(range(n), key=lambda idx: scores[idx])
        peak_indices = [best_idx]

    # Non-maximum suppression within merge_gap_sec, keeping highest-scoring peaks first
    ordered_by_score = sorted(peak_indices, key=lambda idx: scores[idx], reverse=True)
    kept_indices: list[int] = []
    for idx in ordered_by_score:
        ts = timeline[idx].timestamp_sec
        if all(abs(ts - timeline[k].timestamp_sec) > merge_gap_sec for k in kept_indices):
            kept_indices.append(idx)
        if len(kept_indices) >= top_k_candidates:
            break

    segments = transcript_segments or []
    candidates: list[CandidateWindow] = []
    for rank_idx, idx in enumerate(kept_indices):
        pt = timeline[idx]
        w_start = max(0.0, round(pt.timestamp_sec - window_pre_sec, 3))
        w_end = min(round(duration_sec, 3), round(pt.timestamp_sec + window_post_sec, 3))
        if w_end <= w_start:
            continue

        candidates.append(
            CandidateWindow(
                candidate_id=rank_idx,
                peak_timestamp_sec=pt.timestamp_sec,
                window_start_sec=w_start,
                window_end_sec=w_end,
                heuristic_score=pt.heuristic_candidate_score,
                score_source="stage2_heuristic",
                dominant_cues=_identify_dominant_cues(pt),
                signal_breakdown={
                    "visual_anticipation": pt.visual_anticipation,
                    "visual_reveal": pt.visual_reveal,
                    "visual_risk": pt.visual_risk,
                    "visual_change": pt.visual_change,
                    "scene_proximity": pt.scene_proximity,
                    "audio_buildup": pt.audio_buildup,
                    "text_anticipation": pt.text_anticipation,
                    "text_risk": pt.text_risk,
                },
                transcript_excerpt=_extract_transcript_excerpt(segments, w_start, w_end),
            )
        )

    return candidates


def merge_sampling_intervals(candidates: Sequence[CandidateWindow]) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent candidate windows for deduplicated dense sampling."""
    if not candidates:
        return []
    sorted_bounds = sorted((c.window_start_sec, c.window_end_sec) for c in candidates)
    merged: list[tuple[float, float]] = [sorted_bounds[0]]
    for start_s, end_s in sorted_bounds[1:]:
        prev_start, prev_end = merged[-1]
        if start_s <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end_s))
        else:
            merged.append((start_s, end_s))
    return merged

