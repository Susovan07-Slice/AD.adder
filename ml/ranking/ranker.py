"""Stage 6 Final Ranking Engine combining Models A, B, and C with spacing constraints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

from ml.ad_scoring.predictor import AdOpportunityPrediction
from ml.anticipation.predictor import AnticipationPrediction
from ml.event_detection.candidate_generator import CandidateWindow
from ml.interruption_risk.predictor import InterruptionRiskPrediction


@dataclass(frozen=True)
class RankedAdRecommendation:
    """Final ranked advertisement placement recommendation."""

    rank: int
    candidate_id: int
    recommended_timestamp_sec: float
    insertion_window_start_sec: float
    insertion_window_end_sec: float
    estimated_reveal_sec: float
    reveal_proximity_sec: float
    predicted_event: str
    event_probability: float
    anticipation_score: float
    opportunity_probability: float
    opportunity_category: str
    interruption_risk_score: float
    interruption_risk_category: str
    final_opportunity_score: float
    explanation: str
    model_provenance: dict[str, str]
    preview_clip_path: str | None = None
    advisor_note: str | None = None

    def with_preview_clip(self, clip_path: str) -> RankedAdRecommendation:
        """Return a copy with ``preview_clip_path`` populated."""
        return replace(self, preview_clip_path=clip_path)

    def with_advisor_note(self, note: str) -> RankedAdRecommendation:
        """Return a copy with ``advisor_note`` populated."""
        return replace(self, advisor_note=note)

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RejectedCandidateRecord:
    """Audit record for a candidate filtered during final ranking."""

    candidate_id: int
    recommended_timestamp_sec: float
    estimated_reveal_sec: float
    predicted_event: str
    opportunity_probability: float
    interruption_risk_score: float
    rejection_reason: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize rejected candidate record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RankingOutput:
    """Combined accepted recommendations and rejected candidate diagnostics."""

    recommendations: list[RankedAdRecommendation]
    rejected_candidates: list[RejectedCandidateRecord]

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranking output to a JSON-compatible dictionary."""
        return {
            "recommendation_count": len(self.recommendations),
            "rejected_count": len(self.rejected_candidates),
            "recommendations": [r.to_dict() for r in self.recommendations],
            "rejected_candidates": [r.to_dict() for r in self.rejected_candidates],
        }


def _windows_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    return max(a_start, b_start) < min(a_end, b_end)


def _build_recommendation_explanation(
    cand: CandidateWindow,
    ant: AnticipationPrediction,
    opp: AdOpportunityPrediction,
    risk: InterruptionRiskPrediction,
) -> str:
    cues_str = ", ".join(cand.dominant_cues) if cand.dominant_cues else "multimodal signals"
    event_readable = ant.predicted_event.replace("_", " ")
    return (
        f"Anticipated '{event_readable}' (prob={ant.event_probability:.2f}, "
        f"anticipation={ant.anticipation_score:.2f}) expected to reveal around "
        f"{ant.estimated_reveal_sec:.1f}s. Recommended pre-reveal ad insertion at "
        f"{opp.recommended_timestamp_sec:.1f}s ({opp.reveal_proximity_sec:.1f}s before reveal), "
        f"driven by {cues_str}. {risk.explanation}"
    )


def rank_ad_recommendations(
    candidates: Sequence[CandidateWindow],
    anticipation_preds: Sequence[AnticipationPrediction],
    opportunity_preds: Sequence[AdOpportunityPrediction],
    risk_preds: Sequence[InterruptionRiskPrediction],
    max_recommendations: int = 8,
    min_ad_spacing_sec: float = 180.0,
    max_interruption_risk: float = 0.65,
    min_opportunity_score: float = 0.35,
) -> RankingOutput:
    """Combine Models A, B, and C to produce spaced, risk-filtered ad recommendations."""
    if not (
        len(candidates)
        == len(anticipation_preds)
        == len(opportunity_preds)
        == len(risk_preds)
    ):
        raise ValueError("All prediction sequences passed to ranker must have equal length.")

    if not candidates or max_recommendations <= 0:
        return RankingOutput(recommendations=[], rejected_candidates=[])

    eligible: list[
        tuple[float, CandidateWindow, AnticipationPrediction, AdOpportunityPrediction, InterruptionRiskPrediction]
    ] = []
    rejected: list[RejectedCandidateRecord] = []

    for cand, ant, opp, risk in zip(
        candidates, anticipation_preds, opportunity_preds, risk_preds
    ):
        if risk.reject_recommendation or risk.risk_score >= max_interruption_risk:
            rejected.append(
                RejectedCandidateRecord(
                    candidate_id=cand.candidate_id,
                    recommended_timestamp_sec=opp.recommended_timestamp_sec,
                    estimated_reveal_sec=ant.estimated_reveal_sec,
                    predicted_event=ant.predicted_event,
                    opportunity_probability=opp.opportunity_probability,
                    interruption_risk_score=risk.risk_score,
                    rejection_reason="high_interruption_risk",
                    detail=risk.explanation,
                )
            )
            continue

        if opp.opportunity_probability < min_opportunity_score:
            rejected.append(
                RejectedCandidateRecord(
                    candidate_id=cand.candidate_id,
                    recommended_timestamp_sec=opp.recommended_timestamp_sec,
                    estimated_reveal_sec=ant.estimated_reveal_sec,
                    predicted_event=ant.predicted_event,
                    opportunity_probability=opp.opportunity_probability,
                    interruption_risk_score=risk.risk_score,
                    rejection_reason="below_min_opportunity",
                    detail=(
                        f"Opportunity probability {opp.opportunity_probability:.2f} "
                        f"< threshold {min_opportunity_score:.2f}."
                    ),
                )
            )
            continue

        final_score = round(
            float(opp.opportunity_probability * (1.0 - 0.5 * risk.risk_score)),
            4,
        )
        eligible.append((final_score, cand, ant, opp, risk))

    eligible.sort(key=lambda item: item[0], reverse=True)

    accepted: list[RankedAdRecommendation] = []
    for final_score, cand, ant, opp, risk in eligible:
        w_start, w_end = opp.recommended_insertion_window
        ts = opp.recommended_timestamp_sec

        conflict = False
        conflict_reason = ""
        for prev in accepted:
            if abs(ts - prev.recommended_timestamp_sec) < min_ad_spacing_sec:
                conflict = True
                conflict_reason = (
                    f"Within min_ad_spacing_sec ({min_ad_spacing_sec:.1f}s) of rank {prev.rank} "
                    f"at {prev.recommended_timestamp_sec:.1f}s."
                )
                break
            if _windows_overlap(
                w_start,
                w_end,
                prev.insertion_window_start_sec,
                prev.insertion_window_end_sec,
            ):
                conflict = True
                conflict_reason = f"Insertion window overlaps rank {prev.rank}."
                break

        if conflict:
            rejected.append(
                RejectedCandidateRecord(
                    candidate_id=cand.candidate_id,
                    recommended_timestamp_sec=ts,
                    estimated_reveal_sec=ant.estimated_reveal_sec,
                    predicted_event=ant.predicted_event,
                    opportunity_probability=opp.opportunity_probability,
                    interruption_risk_score=risk.risk_score,
                    rejection_reason="spacing_or_overlap_constraint",
                    detail=conflict_reason,
                )
            )
            continue

        accepted.append(
            RankedAdRecommendation(
                rank=len(accepted) + 1,
                candidate_id=cand.candidate_id,
                recommended_timestamp_sec=ts,
                insertion_window_start_sec=w_start,
                insertion_window_end_sec=w_end,
                estimated_reveal_sec=ant.estimated_reveal_sec,
                reveal_proximity_sec=opp.reveal_proximity_sec,
                predicted_event=ant.predicted_event,
                event_probability=ant.event_probability,
                anticipation_score=ant.anticipation_score,
                opportunity_probability=opp.opportunity_probability,
                opportunity_category=opp.opportunity_category,
                interruption_risk_score=risk.risk_score,
                interruption_risk_category=risk.risk_category,
                final_opportunity_score=final_score,
                explanation=_build_recommendation_explanation(cand, ant, opp, risk),
                model_provenance={
                    "anticipation_model": ant.model_source,
                    "opportunity_model": opp.model_source,
                    "risk_model": risk.model_source,
                },
            )
        )
        if len(accepted) >= max_recommendations:
            break

    return RankingOutput(recommendations=accepted, rejected_candidates=rejected)

