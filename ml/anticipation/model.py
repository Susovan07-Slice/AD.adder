"""Custom PyTorch Temporal Transformer Encoder for Event Anticipation (Model A)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ml.anticipation.sequence_builder import TOTAL_SEQUENCE_DIM


EVENT_CATEGORIES: tuple[str, ...] = (
    "unboxing_reveal",
    "cooking_reveal",
    "experiment_result",
    "challenge_outcome",
    "mystery_reveal",
    "no_upcoming_event",
)


@dataclass(frozen=True)
class AnticipationModelConfig:
    """Architecture hyperparameters for ``EventAnticipationTransformer``."""

    input_dim: int = TOTAL_SEQUENCE_DIM
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.1
    max_seq_len: int = 32
    max_reveal_horizon_sec: float = 15.0
    num_classes: int = len(EVENT_CATEGORIES)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a dictionary."""
        return asdict(self)


class EventAnticipationTransformer(nn.Module):
    """Multi-task Temporal Transformer predicting upcoming event, reveal offset, and anticipation."""

    def __init__(self, config: AnticipationModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or AnticipationModelConfig()
        c = self.config

        self.input_proj = nn.Sequential(
            nn.Linear(c.input_dim, c.d_model),
            nn.LayerNorm(c.d_model),
            nn.GELU(),
            nn.Dropout(c.dropout),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, c.max_seq_len, c.d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.nhead,
            dim_feedforward=c.dim_feedforward,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=c.num_layers)
        self.norm = nn.LayerNorm(c.d_model)

        self.event_head = nn.Linear(c.d_model, c.num_classes)
        self.event_prob_head = nn.Linear(c.d_model, 1)
        self.reveal_offset_head = nn.Linear(c.d_model, 1)
        self.anticipation_head = nn.Linear(c.d_model, 1)

    def forward(
        self,
        sequences: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on ``(B, T, input_dim)`` sequences.

        Returns raw logits for event classification/probabilities and normalized
        ``[0, 1]`` predictions for anticipation and relative reveal offset.
        """
        bsz, seq_len, _ = sequences.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}."
            )

        x = self.input_proj(sequences) + self.pos_embedding[:, :seq_len, :]

        key_padding_mask = None
        if valid_mask is not None:
            key_padding_mask = ~valid_mask.bool()

        encoded = self.norm(self.encoder(x, src_key_padding_mask=key_padding_mask))

        if valid_mask is not None:
            weights = valid_mask.float().unsqueeze(-1)
            pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        else:
            pooled = encoded.mean(dim=1)

        event_logits = self.event_head(pooled)
        event_prob = torch.sigmoid(self.event_prob_head(pooled)).squeeze(-1)
        reveal_offset_frac = torch.sigmoid(self.reveal_offset_head(pooled)).squeeze(-1)
        anticipation_score = torch.sigmoid(self.anticipation_head(pooled)).squeeze(-1)

        return {
            "event_logits": event_logits,
            "event_prob": event_prob,
            "reveal_offset_frac": reveal_offset_frac,
            "anticipation_score": anticipation_score,
        }


def save_anticipation_checkpoint(
    checkpoint_path: Path,
    model: EventAnticipationTransformer,
    trained_epochs: int,
    metrics: dict[str, float] | None = None,
    dataset_version: str = "untracked",
) -> Path:
    """Save a trained ``EventAnticipationTransformer`` checkpoint with provenance."""
    if trained_epochs <= 0:
        raise ValueError("Refusing to save checkpoint with trained_epochs <= 0.")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict(),
        "trained_epochs": int(trained_epochs),
        "metrics": metrics or {},
        "dataset_version": dataset_version,
        "event_categories": list(EVENT_CATEGORIES),
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_anticipation_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[EventAnticipationTransformer, dict[str, Any]]:
    """Load and validate a trained ``EventAnticipationTransformer`` checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Anticipation checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    trained_epochs = int(payload.get("trained_epochs", 0))
    if trained_epochs <= 0:
        raise ValueError(
            f"Checkpoint {checkpoint_path} is not marked as trained (trained_epochs={trained_epochs})."
        )

    cfg = AnticipationModelConfig(**payload["model_config"])
    model = EventAnticipationTransformer(cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload

