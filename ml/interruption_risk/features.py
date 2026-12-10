"""Tabular multimodal feature extraction for Interruption Risk Model (Model C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ml.ad_scoring.predictor import AdOpportunityPrediction
from ml.anticipation.predictor import AnticipationPrediction
from ml.audio_processing.acoustic_features import AcousticFeaturesResult
from ml.audio_processing.transcriber import TranscriptSegment
from ml.event_detection.candidate_generator import CandidateWindow
from ml.feature_extraction.clip_extractor import ClipExtractionResult
from ml.feature_extraction.text_features import TextFeatureResult


RISK_FEATURE_NAMES: tuple[str, ...] = (
    "speech_density_around_insert",
    "mid_sentence_break_risk",
    "text_risk_sim",
    "risk_keyword_density",
    "visual_risk_prompt_max",
    "safety_warning_visual_score",
    "tutorial_diagram_visual_score",
    "emotional_moment_visual_score",
    "intense_action_visual_score",
    "audio_energy_spike",
    "climax_proximity_risk",
    "anticipation_score",
)


@dataclass(frozen=True)
class CandidateRiskFeatures:
    """Named interruption-risk feature vector anchored at recommended insertion time."""

    candidate_id: int
    insert_timestamp_sec: float
    vector: np.ndarray  # shape (len(RISK_FEATURE_NAMES),) float32
    feature_map: dict[str, float]


def _extract_prompt_group_scores(
    visual_sources: Sequence[ClipExtractionResult | None],
    win_start: float,
    win_end: float,
) -> dict[str, float]:
    """Extract max visual risk sub-scores inside [win_start, win_end]."""
    scores = {
        "risk_max": 0.0,
        "safety_warning": 0.0,
        "tutorial_diagram": 0.0,
        "emotional_moment": 0.0,
        "intense_action": 0.0,
    }
    target_ids = ("safety_warning", "tutorial_diagram", "emotional_moment", "intense_action")

    for src in visual_sources:
        if src is None or not src.frame_summaries:
            continue
        id_to_col = {pid: idx for idx, pid in enumerate(src.prompt_ids)}
        has_matrix = (
            src.prompt_similarities.ndim == 2
            and src.prompt_similarities.shape[0] == len(src.frame_summaries)
        )
        for i, summary in enumerate(src.frame_summaries):
            if not (win_start <= summary.timestamp_sec <= win_end):
                continue
            scores["risk_max"] = max(scores["risk_max"], float(summary.risk_prompt_max))
            if has_matrix:
                for pid in target_ids:
                    col = id_to_col.get(pid)
                    if col is not None and col < src.prompt_similarities.shape[1]:
                        scores[pid] = max(scores[pid], float(src.prompt_similarities[i, col]))
    return scores


def _compute_dialogue_disruption(
    insert_ts: float,
    transcript_segments: Sequence[TranscriptSegment],
    window_pad_sec: float = 2.5,
) -> tuple[float, float]:
    """Measure speech density around ``insert_ts`` and mid-sentence interruption risk."""
    if not transcript_segments:
        return 0.0, 0.0

    w_start = insert_ts - window_pad_sec
    w_end = insert_ts + window_pad_sec
    total_span = max(1e-3, w_end - w_start)

    covered_sec = 0.0
    mid_sentence = 0.0
    for seg in transcript_segments:
        ov_start = max(w_start, seg.start_sec)
        ov_end = min(w_end, seg.end_sec)
        if ov_end > ov_start:
            covered_sec += ov_end - ov_start

        # Check if insert_ts falls strictly inside an active utterance away from segment edges
        seg_len = seg.end_sec - seg.start_sec
        if seg.start_sec + 0.35 <= insert_ts <= seg.end_sec - 0.35 and seg_len >= 1.0:
            mid_sentence = max(mid_sentence, 0.85)
            # Refine with word-level boundaries when Faster-Whisper produced word timestamps
            if seg.words:
                inside_word = any(
                    (w.start_sec - 0.05) <= insert_ts <= (w.end_sec + 0.05) for w in seg.words
                )
                if inside_word:
                    mid_sentence = 1.0
                else:
                    # Between words inside a continuous clause still carries moderate disruption
                    mid_sentence = max(mid_sentence, 0.70)

    speech_density = float(np.clip(covered_sec / total_span, 0.0, 1.0))
    return round(speech_density, 5), round(float(mid_sentence), 5)


def extract_risk_features(
    candidates: Sequence[CandidateWindow],
    anticipation_preds: Sequence[AnticipationPrediction],
    opportunity_preds: Sequence[AdOpportunityPrediction],
    visual_sources: Sequence[ClipExtractionResult | None] = (),
    acoustic: AcousticFeaturesResult | None = None,
    text: TextFeatureResult | None = None,
    transcript_segments: Sequence[TranscriptSegment] = (),
) -> list[CandidateRiskFeatures]:
    """Extract interruption-risk features centered at each candidate's recommended timestamp."""
    if not (len(candidates) == len(anticipation_preds) == len(opportunity_preds)):
        raise ValueError("candidates, anticipation_preds, and opportunity_preds must match in length.")
    if not candidates:
        return []

    results: list[CandidateRiskFeatures] = []
    for cand, ant, opp in zip(candidates, anticipation_preds, opportunity_preds):
        insert_ts = opp.recommended_timestamp_sec
        eval_start = max(0.0, insert_ts - 3.0)
        eval_end = insert_ts + 3.0

        speech_density, mid_sentence = _compute_dialogue_disruption(
            insert_ts, transcript_segments
        )

        # Text semantic & lexical risk around insertion point
        if text and text.segments:
            matching_txt = [
                s for s in text.segments if s.end_sec >= eval_start and s.start_sec <= eval_end
            ]
        else:
            matching_txt = []
        txt_risk_sim = (
            float(np.max([s.risk_sim for s in matching_txt]))
            if matching_txt
            else float(cand.signal_breakdown.get("text_risk", 0.0))
        )
        risk_hits = sum(s.risk_keyword_hits for s in matching_txt)
        word_count = max(1, len(cand.transcript_excerpt.split()))
        risk_kw_density = min(1.0, risk_hits / max(1.0, word_count / 8.0))

        # Visual risk breakdown
        vis_scores = _extract_prompt_group_scores(visual_sources, eval_start, eval_end)
        if vis_scores["risk_max"] == 0.0:
            vis_scores["risk_max"] = float(cand.signal_breakdown.get("visual_risk", 0.0))

        # Acoustic energy spike around insertion point
        audio_spike = 0.0
        if acoustic and acoustic.has_audio and acoustic.windows:
            local_rms = [
                w.rms_energy
                for w in acoustic.windows
                if w.end_sec >= eval_start and w.start_sec <= eval_end
            ]
            all_rms = [w.rms_energy for w in acoustic.windows]
            global_max = max(all_rms) if all_rms else 0.0
            if local_rms and global_max > 1e-8:
                audio_spike = float(np.clip(max(local_rms) / global_max, 0.0, 1.0))

        # Climax proximity risk: interrupting < 1.0s before reveal ruins the payoff
        prox = max(0.0, ant.estimated_reveal_sec - insert_ts)
        climax_prox_risk = float(np.clip(1.0 - (prox / 1.5), 0.0, 1.0)) if prox < 1.5 else 0.0

        values = [
            float(speech_density),
            float(mid_sentence),
            float(txt_risk_sim),
            float(risk_kw_density),
            float(vis_scores["risk_max"]),
            float(vis_scores["safety_warning"]),
            float(vis_scores["tutorial_diagram"]),
            float(vis_scores["emotional_moment"]),
            float(vis_scores["intense_action"]),
            float(audio_spike),
            float(climax_prox_risk),
            float(ant.anticipation_score),
        ]
        vec = np.array(values, dtype=np.float32)
        fmap = {name: round(float(val), 6) for name, val in zip(RISK_FEATURE_NAMES, values)}
        results.append(
            CandidateRiskFeatures(
                candidate_id=cand.candidate_id,
                insert_timestamp_sec=insert_ts,
                vector=vec,
                feature_map=fmap,
            )
        )

    return results

