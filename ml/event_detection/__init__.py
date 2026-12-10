"""Stage 2-3 multimodal signal fusion, candidate generation, and adaptive sampling."""

from ml.event_detection.adaptive_sampler import (
    AdaptiveSamplingReport,
    CandidateStageArtifacts,
    run_candidate_generation_and_adaptive_sampling,
)
from ml.event_detection.candidate_generator import (
    CandidateWindow,
    generate_candidate_windows,
    merge_sampling_intervals,
)
from ml.event_detection.signal_fusion import TimelinePoint, build_multimodal_timeline

__all__ = [
    "AdaptiveSamplingReport",
    "CandidateStageArtifacts",
    "CandidateWindow",
    "TimelinePoint",
    "build_multimodal_timeline",
    "generate_candidate_windows",
    "merge_sampling_intervals",
    "run_candidate_generation_and_adaptive_sampling",
]
