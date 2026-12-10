"""Video ingestion, metadata, audio extraction, sampling, scene detection, and clipping."""

from ml.video_processing.audio_extract import ExtractedAudioResult, extract_audio_wav
from ml.video_processing.clips import PreviewClipResult, export_preview_clip
from ml.video_processing.frames import (
    SampledFrame,
    sample_frames_in_intervals,
    sample_sparse_frames,
)
from ml.video_processing.metadata import VideoMetadata, extract_video_metadata
from ml.video_processing.pipeline import VideoPreprocessingArtifacts, run_video_preprocessing
from ml.video_processing.scenes import SceneSegment, detect_scenes

__all__ = [
    "ExtractedAudioResult",
    "PreviewClipResult",
    "SampledFrame",
    "SceneSegment",
    "VideoMetadata",
    "VideoPreprocessingArtifacts",
    "detect_scenes",
    "export_preview_clip",
    "extract_audio_wav",
    "extract_video_metadata",
    "run_video_preprocessing",
    "sample_frames_in_intervals",
    "sample_sparse_frames",
]
