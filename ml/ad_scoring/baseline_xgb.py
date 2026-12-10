"""Rule-based and XGBoost tabular baseline for Ad Opportunity Prediction (Model B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from xgboost import XGBClassifier

from ml.ad_scoring.features import OPPORTUNITY_FEATURE_NAMES


def rule_based_opportunity_score(feature_map: dict[str, float]) -> float:
    """Compute transparent baseline ad-opportunity score in [0, 1] (not trained ML)."""
    ant = float(feature_map.get("anticipation_score", 0.0))
    ev_prob = float(feature_map.get("event_probability", 0.0))
    has_event = float(feature_map.get("has_upcoming_event", 0.0))
    prox = float(feature_map.get("reveal_proximity_sec", 0.0))
    vis_ant = float(feature_map.get("pre_reveal_visual_ant", 0.0))
    aud_b = float(feature_map.get("pre_reveal_audio_buildup", 0.0))
    txt_ant = float(feature_map.get("text_anticipation", 0.0))
    txt_rsk = float(feature_map.get("text_risk", 0.0))
    vis_slope = max(0.0, float(feature_map.get("visual_anticipation_slope", 0.0)))
    aud_slope = max(0.0, float(feature_map.get("audio_buildup_slope", 0.0)))

    # Ideal pre-reveal window: 1.5s to 8.0s before the reveal
    if prox <= 0.5:
        prox_factor = 0.25
    elif prox <= 8.0:
        prox_factor = 1.0
    else:
        prox_factor = max(0.4, 1.0 - 0.05 * (prox - 8.0))

    raw = (
        0.32 * ant
        + 0.20 * ev_prob * has_event
        + 0.16 * vis_ant
        + 0.12 * txt_ant
        + 0.10 * aud_b
        + 0.10 * min(1.0, vis_slope + aud_slope)
    )
    score = raw * prox_factor - 0.25 * txt_rsk
    return round(float(np.clip(score, 0.0, 1.0)), 4)


class OpportunityXGBBaseline:
    """XGBoost binary/probability baseline for advertisement opportunity suitability."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.08,
        random_state: int = 42,
    ) -> None:
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
        )
        self.trained_samples: int = 0
        self.dataset_version: str = "untrained"
        self.metrics: dict[str, float] = {}

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        dataset_version: str = "pilot_v1",
        metrics: dict[str, float] | None = None,
    ) -> OpportunityXGBBaseline:
        """Fit XGBoost classifier on video-split tabular opportunity features."""
        if features.ndim != 2 or features.shape[1] != len(OPPORTUNITY_FEATURE_NAMES):
            raise ValueError(
                f"Expected features shape (N, {len(OPPORTUNITY_FEATURE_NAMES)}), got {features.shape}."
            )
        if features.shape[0] < 2 or len(np.unique(labels)) < 2:
            raise ValueError("XGBoost baseline requires >=2 samples with at least 2 label classes.")

        self.model.fit(features, labels)
        self.trained_samples = int(features.shape[0])
        self.dataset_version = dataset_version
        self.metrics = metrics or {}
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Predict positive opportunity probabilities for ``(N, D)`` feature rows."""
        if self.trained_samples <= 0:
            raise RuntimeError("OpportunityXGBBaseline has not been trained.")
        if features.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        probs = self.model.predict_proba(features)[:, 1]
        return np.clip(probs, 0.0, 1.0).astype(np.float32)

    def save(self, model_path: Path) -> Path:
        """Save XGBoost JSON/UBJ model and companion provenance metadata."""
        if self.trained_samples <= 0:
            raise ValueError("Refusing to save an untrained OpportunityXGBBaseline.")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(model_path))
        meta_path = model_path.with_suffix(".meta.json")
        meta_payload: dict[str, Any] = {
            "trained_samples": self.trained_samples,
            "dataset_version": self.dataset_version,
            "feature_names": list(OPPORTUNITY_FEATURE_NAMES),
            "metrics": self.metrics,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        return model_path

    @classmethod
    def load(cls, model_path: Path) -> OpportunityXGBBaseline:
        """Load and validate a trained XGBoost baseline checkpoint."""
        if not model_path.exists():
            raise FileNotFoundError(f"XGBoost model not found: {model_path}")
        meta_path = model_path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise ValueError(f"Missing provenance metadata file: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        trained_samples = int(meta.get("trained_samples", 0))
        if trained_samples <= 0:
            raise ValueError("XGBoost checkpoint is not marked as trained (trained_samples <= 0).")
        if tuple(meta.get("feature_names", ())) != OPPORTUNITY_FEATURE_NAMES:
            raise ValueError("XGBoost checkpoint feature schema mismatch.")

        instance = cls()
        instance.model.load_model(str(model_path))
        instance.trained_samples = trained_samples
        instance.dataset_version = str(meta.get("dataset_version", "unknown"))
        instance.metrics = dict(meta.get("metrics", {}))
        return instance

