"""Optional external model and analysis service interfaces."""

from ml.services.advisor import CandidateAdvice, LocalAdvisor, VideoUnderstandingAdvisor
from ml.services.gemini_advisor import GeminiVideoAdvisor

__all__ = [
    "CandidateAdvice",
    "GeminiVideoAdvisor",
    "LocalAdvisor",
    "VideoUnderstandingAdvisor",
]
