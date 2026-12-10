"""PyTorch neural Ad Opportunity ranker with temperature-scaled calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ml.ad_scoring.features import OPPORTUNITY_FEATURE_NAMES


@dataclass(frozen=True)
class OpportunityNetConfig:
    """Hyperparameters for ``AdOpportunityNet``."""

    input_dim: int = len(OPPORTUNITY_FEATURE_NAMES)
    hidden_dim: int = 64
    dropout: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a dictionary."""
        return asdict(self)


class AdOpportunityNet(nn.Module):
    """Lightweight calibrated MLP predicting advertisement insertion suitability."""

    def __init__(self, config: OpportunityNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or OpportunityNetConfig()
        c = self.config

        self.net = nn.Sequential(
            nn.Linear(c.input_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.hidden_dim, c.hidden_dim // 2),
            nn.LayerNorm(c.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(c.hidden_dim // 2, 1),
        )
        # Positive calibration temperature for post-hoc probability scaling
        self.log_temperature = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> torch.Tensor:
        """Return strictly positive calibration temperature."""
        return torch.exp(self.log_temperature).clamp(min=0.1, max=10.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return unscaled logits of shape ``(B,)``."""
        return self.net(features).squeeze(-1)

    def predict_calibrated_proba(self, features: torch.Tensor) -> torch.Tensor:
        """Return temperature-scaled probabilities in ``[0, 1]``."""
        logits = self.forward(features)
        return torch.sigmoid(logits / self.temperature)


def save_opportunity_checkpoint(
    checkpoint_path: Path,
    model: AdOpportunityNet,
    trained_epochs: int,
    feature_mean: list[float] | None = None,
    feature_std: list[float] | None = None,
    metrics: dict[str, float] | None = None,
    dataset_version: str = "untracked",
) -> Path:
    """Save a trained ``AdOpportunityNet`` checkpoint with normalization stats."""
    if trained_epochs <= 0:
        raise ValueError("Refusing to save checkpoint with trained_epochs <= 0.")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict(),
        "trained_epochs": int(trained_epochs),
        "feature_mean": feature_mean or [0.0] * model.config.input_dim,
        "feature_std": feature_std or [1.0] * model.config.input_dim,
        "metrics": metrics or {},
        "dataset_version": dataset_version,
        "feature_names": list(OPPORTUNITY_FEATURE_NAMES),
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_opportunity_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[AdOpportunityNet, dict[str, Any]]:
    """Load and validate a trained ``AdOpportunityNet`` checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Opportunity checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    trained_epochs = int(payload.get("trained_epochs", 0))
    if trained_epochs <= 0:
        raise ValueError(
            f"Checkpoint {checkpoint_path} is not marked as trained (trained_epochs={trained_epochs})."
        )

    cfg = OpportunityNetConfig(**payload["model_config"])
    model = AdOpportunityNet(cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload

