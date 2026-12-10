"""Model C unified predictor for interruption risk scoring and rejection gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ml.event_detection.candidate_generator import CandidateWindow
from ml.interruption_risk.features import CandidateRiskFeatures
from ml.interruption_risk.model import (
    RiskClassifierBaseline,
    infer_risk_category_and_explanation,
)


@dataclass(frozen=True)
class InterruptionRiskPrediction:
    """Predicted interruption risk score, category, rejection flag, and explanation."""

    candidate_id: int
    insert_timestamp_sec: float
    risk_score: float
    risk_category: str
    reject_recommendation: bool
    explanation: str
    model_source: str  # rule_risk_baseline | trained_risk_classifier

    def to_dict(self) -> dict[str, Any]:
        """Serialize interruption risk prediction to a JSON-compatible dictionary."""
        return asdict(self)


def predict_interruption_risk(
    candidates: Sequence[CandidateWindow],
    risk_features: Sequence[CandidateRiskFeatures],
    max_interruption_risk: float = 0.65,
    classifier_path: Path | None = None,
) -> list[InterruptionRiskPrediction]:
    """Evaluate interruption risk and reject unsuitable placements regardless of suspense."""
    if len(candidates) != len(risk_features):
        raise ValueError("candidates and risk_features must have equal length.")
    if not candidates:
        return []

    clf_probs: np.ndarray | None = None
    model_source = "rule_risk_baseline"
    if classifier_path is not None and classifier_path.exists():
        clf = RiskClassifierBaseline.load(classifier_path)
        matrix = np.stack([rf.vector for rf in risk_features], axis=0).astype(np.float32)
        clf_probs = clf.predict_risk_proba(matrix)
        model_source = "trained_risk_classifier"

    predictions: list[InterruptionRiskPrediction] = []
    for idx, (cand, rf) in enumerate(zip(candidates, risk_features)):
        category, rule_score, explanation = infer_risk_category_and_explanation(
            rf.feature_map, cand.transcript_excerpt
        )
        if clf_probs is not None:
            model_score = float(clf_probs[idx])
            # Hard safety/emotional guardrail ensures critical scenes stay protected
            if category in {"safety_critical", "emotional_sensitive"} and rule_score >= 0.70:
                final_score = round(max(model_score, rule_score), 4)
            else:
                final_score = round(model_score, 4)
        else:
            final_score = rule_score

        reject = final_score >= max_interruption_risk
        if reject and "rejected" not in explanation.lower():
            explanation = f"REJECTED ({final_score:.2f} >= {max_interruption_risk:.2f}): {explanation}"

        predictions.append(
            InterruptionRiskPrediction(
                candidate_id=cand.candidate_id,
                insert_timestamp_sec=rf.insert_timestamp_sec,
                risk_score=final_score,
                risk_category=category,
                reject_recommendation=bool(reject),
                explanation=explanation,
                model_source=model_source,
            )
        )
    return predictions

