"""Training and MLflow logging for XGBoost Opportunity and Risk baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from ml.ad_scoring.baseline_xgb import OpportunityXGBBaseline
from ml.interruption_risk.model import RiskClassifierBaseline
from ml.training.dataset_builder import TrainingSampleBundle
from ml.training.mlflow_utils import configure_mlflow_experiment


@dataclass(frozen=True)
class BaselineTrainingReport:
    """Trained checkpoint paths and validation metrics for XGBoost baselines."""

    opportunity_model_path: str
    risk_model_path: str
    opportunity_val_metrics: dict[str, float]
    risk_val_metrics: dict[str, float]
    mlflow_run_id: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize training report to a JSON-compatible dictionary."""
        return asdict(self)


def _compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, prefix: str) -> dict[str, float]:
    preds = (probs >= 0.5).astype(np.int64)
    metrics: dict[str, float] = {
        f"{prefix}_accuracy": round(float(accuracy_score(y_true, preds)), 4),
        f"{prefix}_f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
    }
    if len(np.unique(y_true)) >= 2:
        metrics[f"{prefix}_roc_auc"] = round(float(roc_auc_score(y_true, probs)), 4)
    return metrics


def train_xgboost_baselines(
    train_bundle: TrainingSampleBundle,
    val_bundle: TrainingSampleBundle,
    checkpoints_dir: Path,
    dataset_version: str = "pilot_v1",
    tracking_uri: str | None = None,
    experiment_name: str = "ad_adder_baselines",
    seed: int = 42,
) -> BaselineTrainingReport:
    """Train Model B and Model C XGBoost baselines and log runs to MLflow."""
    if train_bundle.size < 2:
        raise ValueError("Need at least 2 training samples to train XGBoost baselines.")

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    configure_mlflow_experiment(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        default_dir=checkpoints_dir.parent / "mlflow",
    )

    with mlflow.start_run(run_name=f"xgb_baselines_{dataset_version}") as run:
        mlflow.log_params(
            {
                "dataset_version": dataset_version,
                "train_samples": train_bundle.size,
                "val_samples": val_bundle.size,
                "seed": seed,
            }
        )

        # Model B: Opportunity XGBoost
        opp_xgb = OpportunityXGBBaseline(random_state=seed)
        opp_xgb.fit(
            train_bundle.opp_features,
            train_bundle.opp_labels,
            dataset_version=dataset_version,
        )
        opp_val_probs = opp_xgb.predict_proba(val_bundle.opp_features)
        opp_metrics = (
            _compute_binary_metrics(val_bundle.opp_labels, opp_val_probs, "val_opp")
            if val_bundle.size > 0
            else {}
        )
        opp_xgb.metrics = opp_metrics
        opp_path = opp_xgb.save(checkpoints_dir / "model_b_xgb.ubj")

        # Model C: Interruption Risk XGBoost
        risk_xgb = RiskClassifierBaseline(random_state=seed)
        risk_xgb.fit(
            train_bundle.risk_features,
            train_bundle.risk_labels,
            dataset_version=dataset_version,
        )
        risk_val_probs = risk_xgb.predict_risk_proba(val_bundle.risk_features)
        risk_metrics = (
            _compute_binary_metrics(val_bundle.risk_labels, risk_val_probs, "val_risk")
            if val_bundle.size > 0
            else {}
        )
        risk_xgb.metrics = risk_metrics
        risk_path = risk_xgb.save(checkpoints_dir / "model_c_risk.ubj")

        all_metrics = {**opp_metrics, **risk_metrics}
        if all_metrics:
            mlflow.log_metrics(all_metrics)
        mlflow.log_artifact(str(opp_path))
        mlflow.log_artifact(str(risk_path))

        run_id = run.info.run_id

    return BaselineTrainingReport(
        opportunity_model_path=str(opp_path),
        risk_model_path=str(risk_path),
        opportunity_val_metrics=opp_metrics,
        risk_val_metrics=risk_metrics,
        mlflow_run_id=run_id,
    )

