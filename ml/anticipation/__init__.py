"""Model A: Multimodal Temporal Event Anticipation."""

from ml.anticipation.model import (
    EVENT_CATEGORIES,
    AnticipationModelConfig,
    EventAnticipationTransformer,
    load_anticipation_checkpoint,
    save_anticipation_checkpoint,
)
from ml.anticipation.predictor import (
    AnticipationPrediction,
    predict_event_anticipation,
)
from ml.anticipation.sequence_builder import (
    TOTAL_SEQUENCE_DIM,
    CandidateSequence,
    build_candidate_sequence,
)

__all__ = [
    "AnticipationModelConfig",
    "AnticipationPrediction",
    "CandidateSequence",
    "EVENT_CATEGORIES",
    "EventAnticipationTransformer",
    "TOTAL_SEQUENCE_DIM",
    "build_candidate_sequence",
    "load_anticipation_checkpoint",
    "predict_event_anticipation",
    "save_anticipation_checkpoint",
]
