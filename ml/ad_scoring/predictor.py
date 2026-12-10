"""Model B unified predictor for advertisement opportunity and pre-reveal insertion windows."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ml.ad_scoring.baseline_xgb import OpportunityXGBBaseline, rule_based_opportunity_score
from ml.ad_scoring.features import CandidateOpportunityFeatures
from ml.ad_scoring.neural_ranker import load_opportunity_checkpoint
from ml.anticipation.predictor import AnticipationPrediction
from ml.core.device import DeviceManager
from ml.event_detection.candidate_generator import CandidateWindow


@dataclass(frozen=True)
class AdOpportunityPrediction:
    """Predicted ad-insertion opportunity score and pre-reveal timing window."""

    candidate_id: int
    opportunity_probability: float
    opportunity_category: str  # prime_pre_reveal | moderate_curiosity | low_suitability
    recommended_timestamp_sec: float
    recommended_insertion_window: tuple[float, float]
    reveal_proximity_sec: float
    model_source: str  # rule_baseline | trained_xgboost | trained_neural_opportunity

    def to_dict(self) -> dict[str, Any]:
        """Serialize opportunity prediction to a JSON-compatible dictionary."""
        return asdict(self)


def _categorize_opportunity(prob: float) -> str:
    if prob >= 0.65:
        return "prime_pre_reveal"
    if prob >= 0.35:
        return "moderate_curiosity"
    return "low_suitability"


def _compute_pre_reveal_window(
    candidate: CandidateWindow,
    anticipation: AnticipationPrediction,
) -> tuple[float, tuple[float, float], float]:
    """Place recommended insertion strictly before the estimated reveal timestamp."""
    reveal_ts = anticipation.estimated_reveal_sec
    w_start = candidate.window_start_sec

    # Anchor insertion 2.0-5.0s before reveal while remaining inside candidate bounds
    safe_end = max(w_start, min(candidate.window_end_sec, reveal_ts - 0.5))
    if safe_end <= w_start:
        safe_end = min(reveal_ts, candidate.peak_timestamp_sec)
        safe_start = max(0.0, safe_end - 2.0)
    else:
        safe_start = max(w_start, safe_end - 5.0)

    rec_ts = round(max(safe_start, min(safe_end, reveal_ts - 2.0)), 3)
    if rec_ts > reveal_ts:
        rec_ts = round(reveal_ts, 3)

    prox = round(max(0.0, reveal_ts - rec_ts), 3)
    return rec_ts, (round(safe_start, 3), round(safe_end, 3)), prox


def predict_ad_opportunity(
    candidates: Sequence[CandidateWindow],
    anticipation_preds: Sequence[AnticipationPrediction],
    opportunity_features: Sequence[CandidateOpportunityFeatures],
    device_manager: DeviceManager,
    neural_checkpoint_path: Path | None = None,
    xgb_model_path: Path | None = None,
) -> list[AdOpportunityPrediction]:
    """Score advertisement insertion opportunities using trained neural/XGB models or baseline."""
    if not (len(candidates) == len(anticipation_preds) == len(opportunity_features)):
        raise ValueError("candidates, anticipation_preds, and opportunity_features lengths must match.")
    if not candidates:
        return []

    feat_matrix = np.stack([f.vector for f in opportunity_features], axis=0).astype(np.float32)

    if neural_checkpoint_path is not None and neural_checkpoint_path.exists():
        model, payload = load_opportunity_checkpoint(
            neural_checkpoint_path, device_manager.torch_device
        )
        mean = np.array(payload["feature_mean"], dtype=np.float32)
        std = np.maximum(np.array(payload["feature_std"], dtype=np.float32), 1e-6)
        norm_x = (feat_matrix - mean) / std
        tensor_x = torch.from_numpy(norm_x).to(device_manager.torch_device)
        with torch.no_grad(), device_manager.autocast_context():
            probs = model.predict_calibrated_proba(tensor_x).float().cpu().numpy()
        device_manager.clear_cache()
        model_source = "trained_neural_opportunity"
    elif xgb_model_path is not None and xgb_model_path.exists():
        xgb = OpportunityXGBBaseline.load(xgb_model_path)
        probs = xgb.predict_proba(feat_matrix)
        model_source = "trained_xgboost"
    else:
        probs = np.array(
            [rule_based_opportunity_score(f.feature_map) for f in opportunity_features],
            dtype=np.float32,
        )
        model_source = "rule_baseline"

    predictions: list[AdOpportunityPrediction] = []
    for i, (cand, ant) in enumerate(zip(candidates, anticipation_preds)):
        prob = round(float(np.clip(probs[i], 0.0, 1.0)), 4)
        rec_ts, window_bounds, prox = _compute_pre_reveal_window(cand, ant)
        predictions.append(
            AdOpportunityPrediction(
                candidate_id=cand.candidate_id,
                opportunity_probability=prob,
                opportunity_category=_categorize_opportunity(prob),
                recommended_timestamp_sec=rec_ts,
                recommended_insertion_window=window_bounds,
                reveal_proximity_sec=prox,
                model_source=model_source,
            )
        )
    return predictions

