"""Evaluation metrics, placement baselines, and latency/VRAM benchmarking."""

from ml.evaluation.baselines import (
    audio_silence_baseline,
    fixed_interval_baseline,
    scene_transition_baseline,
)
from ml.evaluation.benchmark import (
    RuntimeBenchmarkReport,
    benchmark_video_pipeline,
    evaluate_strategies_on_test_split,
)
from ml.evaluation.metrics import (
    RankingMetrics,
    evaluate_corpus_ranking,
    evaluate_event_classification,
    evaluate_interruption_risk,
    evaluate_timestamp_localization,
    evaluate_video_ranking,
)

__all__ = [
    "RankingMetrics",
    "RuntimeBenchmarkReport",
    "audio_silence_baseline",
    "benchmark_video_pipeline",
    "evaluate_corpus_ranking",
    "evaluate_event_classification",
    "evaluate_interruption_risk",
    "evaluate_strategies_on_test_split",
    "evaluate_timestamp_localization",
    "evaluate_video_ranking",
    "fixed_interval_baseline",
    "scene_transition_baseline",
]
