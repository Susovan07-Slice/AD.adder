"""Tabular feature extraction for Advertisement Opportunity Prediction (Model B)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ml.anticipation.predictor import AnticipationPrediction
from ml.audio_processing.acoustic_features import AcousticFeaturesResult
from ml.event_detection.candidate_generator import CandidateWindow
from ml.feature_extraction.clip_extractor import ClipExtractionResult, FrameVisualSummary
from ml.feature_extraction.text_features import TextFeatureResult
from ml.video_processing.scenes import SceneSegment


OPPORTUNITY_FEATURE_NAMES: tuple[str, ...] = (
    "anticipation_score",
    "event_probability",
    "reveal_proximity_sec",
    "has_upcoming_event",
    "pre_reveal_visual_ant",
    "pre_reveal_visual_change",
    "visual_anticipation_slope",
    "post_reveal_visual_reveal",
    "pre_reveal_audio_buildup",
    "audio_buildup_slope",
    "pre_reveal_audio_rms",
    "text_anticipation",
    "text_risk",
    "curiosity_density",
    "normalized_video_pos",
    "time_since_last_scene_cut_sec",
    "time_to_next_scene_cut_sec",
    "stage2_heuristic_score",
)


@dataclass(frozen=True)
class CandidateOpportunityFeatures:
    """Named tabular feature vector for a single candidate ad window."""

    candidate_id: int
    vector: np.ndarray  # shape (len(OPPORTUNITY_FEATURE_NAMES),) float32
    feature_map: dict[str, float]


def _merge_visual_summaries(
    visual_sources: Sequence[ClipExtractionResult | None],
) -> list[FrameVisualSummary]:
    by_idx: dict[int, FrameVisualSummary] = {}
    for src in visual_sources:
        if src is None:
            continue
        for item in src.frame_summaries:
            if item.frame_index not in by_idx or item.sampling_mode == "dense":
                by_idx[item.frame_index] = item
    return sorted(by_idx.values(), key=lambda s: s.timestamp_sec)


def _compute_slope(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mid = max(1, len(values) // 2)
    early = float(np.mean(values[:mid]))
    late = float(np.mean(values[mid:]))
    return late - early


def extract_opportunity_features(
    candidates: Sequence[CandidateWindow],
    anticipation_preds: Sequence[AnticipationPrediction],
    video_duration_sec: float,
    visual_sources: Sequence[ClipExtractionResult | None] = (),
    acoustic: AcousticFeaturesResult | None = None,
    text: TextFeatureResult | None = None,
    scenes: Sequence[SceneSegment] = (),
) -> list[CandidateOpportunityFeatures]:
    """Build Model B tabular feature vectors aligned to pre-reveal candidate intervals."""
    if len(candidates) != len(anticipation_preds):
        raise ValueError("candidates and anticipation_preds must have equal length.")
    if not candidates:
        return []

    vis_summaries = _merge_visual_summaries(visual_sources)
    cut_times = sorted(s.start_sec for s in scenes if s.start_sec > 0.0)
    safe_duration = max(1.0, float(video_duration_sec))

    results: list[CandidateOpportunityFeatures] = []
    for cand, ant in zip(candidates, anticipation_preds):
        peak_ts = cand.peak_timestamp_sec
        reveal_ts = ant.estimated_reveal_sec
        reveal_prox = max(0.0, reveal_ts - peak_ts)
        has_event = 0.0 if ant.predicted_event == "no_upcoming_event" else 1.0

        # Pre-reveal vs post-reveal visual cues
        pre_vis = [
            f
            for f in vis_summaries
            if cand.window_start_sec <= f.timestamp_sec <= max(peak_ts, reveal_ts)
        ]
        post_vis = [
            f
            for f in vis_summaries
            if reveal_ts <= f.timestamp_sec <= max(reveal_ts + 4.0, cand.window_end_sec)
        ]

        pre_vis_ant = float(np.mean([f.anticipation_prompt_max for f in pre_vis])) if pre_vis else float(
            cand.signal_breakdown.get("visual_anticipation", 0.0)
        )
        pre_vis_chg = float(np.mean([f.visual_change_delta for f in pre_vis])) if pre_vis else float(
            cand.signal_breakdown.get("visual_change", 0.0)
        )
        vis_slope = _compute_slope([f.anticipation_prompt_max for f in pre_vis])
        post_vis_rev = float(np.max([f.reveal_prompt_max for f in post_vis])) if post_vis else float(
            cand.signal_breakdown.get("visual_reveal", 0.0)
        )

        # Acoustic buildup before reveal
        if acoustic and acoustic.has_audio and acoustic.windows:
            pre_ac = [
                w
                for w in acoustic.windows
                if w.end_sec >= cand.window_start_sec and w.start_sec <= max(peak_ts, reveal_ts)
            ]
        else:
            pre_ac = []
        pre_aud_buildup = float(np.mean([w.buildup_cue for w in pre_ac])) if pre_ac else float(
            cand.signal_breakdown.get("audio_buildup", 0.0)
        )
        aud_slope = _compute_slope([w.buildup_cue for w in pre_ac])
        pre_aud_rms = float(np.mean([w.rms_energy for w in pre_ac])) if pre_ac else 0.0

        # Transcript semantic & curiosity density
        if text and text.segments:
            segs = [
                s
                for s in text.segments
                if s.end_sec >= cand.window_start_sec and s.start_sec <= cand.window_end_sec
            ]
        else:
            segs = []
        txt_ant = float(np.max([s.anticipation_sim for s in segs])) if segs else float(
            cand.signal_breakdown.get("text_anticipation", 0.0)
        )
        txt_rsk = float(np.max([s.risk_sim for s in segs])) if segs else float(
            cand.signal_breakdown.get("text_risk", 0.0)
        )
        word_count = max(1, len(cand.transcript_excerpt.split()))
        cur_hits = sum(s.curiosity_keyword_hits for s in segs)
        cur_density = min(1.0, cur_hits / max(1.0, word_count / 10.0))

        # Scene cut distances around peak
        prev_cuts = [c for c in cut_times if c <= peak_ts]
        next_cuts = [c for c in cut_times if c > peak_ts]
        since_cut = (peak_ts - prev_cuts[-1]) if prev_cuts else peak_ts
        to_cut = (next_cuts[0] - peak_ts) if next_cuts else max(0.0, safe_duration - peak_ts)

        values = [
            float(ant.anticipation_score),
            float(ant.event_probability),
            float(reveal_prox),
            float(has_event),
            float(pre_vis_ant),
            float(pre_vis_chg),
            float(vis_slope),
            float(post_vis_rev),
            float(pre_aud_buildup),
            float(aud_slope),
            float(pre_aud_rms),
            float(txt_ant),
            float(txt_rsk),
            float(cur_density),
            float(np.clip(peak_ts / safe_duration, 0.0, 1.0)),
            float(min(60.0, since_cut)),
            float(min(60.0, to_cut)),
            float(cand.heuristic_score),
        ]
        vec = np.array(values, dtype=np.float32)
        fmap = {name: round(float(val), 6) for name, val in zip(OPPORTUNITY_FEATURE_NAMES, values)}
        results.append(
            CandidateOpportunityFeatures(
                candidate_id=cand.candidate_id,
                vector=vec,
                feature_map=fmap,
            )
        )

    return results

