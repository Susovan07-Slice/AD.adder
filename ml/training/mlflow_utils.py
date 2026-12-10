"""Shared MLflow SQLite tracking and artifact directory configuration."""

from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


def configure_mlflow_experiment(
    experiment_name: str,
    tracking_uri: str | None,
    default_dir: Path,
) -> None:
    """Configure MLflow SQLite tracking and a co-located artifact root."""
    default_dir.mkdir(parents=True, exist_ok=True)
    uri = tracking_uri or f"sqlite:///{(default_dir / 'mlflow.db').resolve().as_posix()}"
    mlflow.set_tracking_uri(uri)

    client = MlflowClient(tracking_uri=uri)
    if client.get_experiment_by_name(experiment_name) is None:
        artifact_dir = (default_dir / "mlartifacts").resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)
        client.create_experiment(
            name=experiment_name,
            artifact_location=artifact_dir.as_uri(),
        )
    mlflow.set_experiment(experiment_name)

