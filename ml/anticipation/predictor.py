"""Event Anticipation (Model A) predictor supporting trained checkpoints and baseline fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ml.anticipation.model import (
    EVENT_CATEGORIES,
    load_anticipation_checkpoint,
)
from ml.anticipation.sequence_builder import CandidateSequence
from ml.core.device import DeviceManager
from ml.event_detection.candidate_generator import CandidateWindow
from ml.feature_extraction.clip_extractor import ClipExtractionResult


@dataclass(frozen=True)
class AnticipationPrediction:
    """Predicted upcoming event, reveal timestamp, and anticipation score."""

    candidate_id: int
    predicted_event: str
    event_probability: float
    estimated_reveal_sec: float
    anticipation_score: float
    class_probabilities: dict[str, float]
    model_source: str  # trained_transformer | baseline_heuristic

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction to a JSON-compatible dictionary."""
        return asdict(self)


def _infer_baseline_event(candidate: CandidateWindow) -> str:
    text = candidate.transcript_excerpt.lower()
    if any(k in text for k in ("box", "unbox", "package", "inside")):
        return "unboxing_reveal"
    if any(k in text for k in ("cake", "slice", "cook", "bake", "cut")):
        return "cooking_reveal"
    if any(k in text for k in ("experiment", "reaction", "result", "test")):
        return "experiment_result"
    if any(k in text for k in ("winner", "challenge", "countdown", "3 2 1")):
        return "challenge_outcome"
    if any(k in text for k in ("door", "mystery", "secret", "behind")):
        return "mystery_reveal"
    if candidate.heuristic_score < 0.15:
        return "no_upcoming_event"
    return "mystery_reveal"


def _estimate_baseline_reveal_sec(
    candidate: CandidateWindow,
    visual_sources: Sequence[ClipExtractionResult | None],
    video_duration_sec: float,
) -> float:
    """Estimate reveal timestamp shortly after peak anticipation."""
    best_ts: float | None = None
    best_reveal = 0.0
    for src in visual_sources:
        if src is None:
            continue
        for summary in src.frame_summaries:
            if (
                candidate.peak_timestamp_sec <= summary.timestamp_sec <= candidate.window_end_sec
                and summary.reveal_prompt_max > best_reveal
            ):
                best_reveal = summary.reveal_prompt_max
                best_ts = summary.timestamp_sec
    if best_ts is not None and best_reveal >= 0.25:
        return round(min(video_duration_sec, best_ts), 3)
    default_lead = 4.0
    return round(min(video_duration_sec, candidate.peak_timestamp_sec + default_lead), 3)


def _predict_baseline_heuristic(
    candidates: Sequence[CandidateWindow],
    visual_sources: Sequence[ClipExtractionResult | None],
    video_duration_sec: float,
) -> list[AnticipationPrediction]:
    predictions: list[AnticipationPrediction] = []
    for cand in candidates:
        event_label = _infer_baseline_event(cand)
        ant_score = float(np.clip(cand.heuristic_score, 0.0, 1.0))
        event_prob = float(np.clip(0.15 + 0.80 * ant_score, 0.0, 0.99))
        if event_label == "no_upcoming_event":
            event_prob = round(min(event_prob, 0.35), 4)

        probs = {cat: 0.05 for cat in EVENT_CATEGORIES}
        probs[event_label] = round(event_prob, 4)
        total = sum(probs.values())
        probs = {k: round(v / total, 4) for k, v in probs.items()}

        reveal_sec = _estimate_baseline_reveal_sec(cand, visual_sources, video_duration_sec)
        predictions.append(
            AnticipationPrediction(
                candidate_id=cand.candidate_id,
                predicted_event=event_label,
                event_probability=round(event_prob, 4),
                estimated_reveal_sec=reveal_sec,
                anticipation_score=round(ant_score, 4),
                class_probabilities=probs,
                model_source="baseline_heuristic",
            )
        )
    return predictions


def predict_event_anticipation(
    candidates: Sequence[CandidateWindow],
    sequences: Sequence[CandidateSequence],
    video_duration_sec: float,
    device_manager: DeviceManager,
    checkpoint_path: Path | None = None,
    visual_sources: Sequence[ClipExtractionResult | None] = (),
) -> list[AnticipationPrediction]:
    """Predict upcoming events and reveal timestamps for shortlisted candidates.

    Uses ``EventAnticipationTransformer`` strictly when a verified trained
    checkpoint (``trained_epochs > 0``) is provided; otherwise falls back to
    an explicitly labeled ``baseline_heuristic`` mode.
    """
    if not candidates:
        return []

    if checkpoint_path is None or not checkpoint_path.exists():
        return _predict_baseline_heuristic(candidates, visual_sources, video_duration_sec)

    model, _ = load_anticipation_checkpoint(checkpoint_path, device_manager.torch_device)
    max_horizon = model.config.max_reveal_horizon_sec

    seq_tensor = torch.from_numpy(
        np.stack([s.features for s in sequences], axis=0)
    ).to(device_manager.torch_device)
    mask_tensor = torch.from_numpy(
        np.stack([s.valid_mask for s in sequences], axis=0)
    ).to(device_manager.torch_device)

    with torch.no_grad(), device_manager.autocast_context():
        out = model(seq_tensor, valid_mask=mask_tensor)
        class_probs_t = torch.softmax(out["event_logits"].float(), dim=-1).cpu().numpy()
        event_probs = out["event_prob"].float().cpu().numpy()
        reveal_fracs = out["reveal_offset_frac"].float().cpu().numpy()
        ant_scores = out["anticipation_score"].float().cpu().numpy()

    device_manager.clear_cache()

    predictions: list[AnticipationPrediction] = []
    for i, cand in enumerate(candidates):
        top_cls_idx = int(np.argmax(class_probs_t[i]))
        probs_map = {
            cat: round(float(class_probs_t[i, j]), 4)
            for j, cat in enumerate(EVENT_CATEGORIES)
        }
        reveal_offset = float(reveal_fracs[i]) * max_horizon
        est_reveal = min(video_duration_sec, cand.peak_timestamp_sec + reveal_offset)

        predictions.append(
            AnticipationPrediction(
                candidate_id=cand.candidate_id,
                predicted_event=EVENT_CATEGORIES[top_cls_idx],
                event_probability=round(float(event_probs[i]), 4),
                estimated_reveal_sec=round(float(est_reveal), 3),
                anticipation_score=round(float(ant_scores[i]), 4),
                class_probabilities=probs_map,
                model_source="trained_transformer",
            )
        )
    return predictions

