"""CLIP visual feature extraction and transcript semantic encoding."""

from ml.feature_extraction.clip_extractor import (
    ClipExtractionResult,
    FrameVisualSummary,
    extract_clip_features,
)
from ml.feature_extraction.pipeline import (
    FeatureExtractionArtifacts,
    run_feature_extraction,
)
from ml.feature_extraction.text_features import (
    TextFeatureResult,
    TextSegmentSummary,
    extract_transcript_features,
)
from ml.feature_extraction.visual_prompts import DEFAULT_VISUAL_PROMPTS, SemanticPrompt

__all__ = [
    "ClipExtractionResult",
    "DEFAULT_VISUAL_PROMPTS",
    "FeatureExtractionArtifacts",
    "FrameVisualSummary",
    "SemanticPrompt",
    "TextFeatureResult",
    "TextSegmentSummary",
    "extract_clip_features",
    "extract_transcript_features",
    "run_feature_extraction",
]
