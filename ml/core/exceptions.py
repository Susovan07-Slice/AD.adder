"""Custom exception hierarchy for AD.ADDER."""

from __future__ import annotations


class AdAdderError(Exception):
    """Base exception for all AD.ADDER errors."""


class ConfigurationError(AdAdderError):
    """Raised when configuration files or environment settings are invalid."""


class VideoValidationError(AdAdderError):
    """Raised when an input video is missing, unreadable, or unsupported."""


class MediaProcessingError(AdAdderError):
    """Raised when video or audio extraction/decoding fails."""


class ExternalServiceError(AdAdderError):
    """Raised when an optional external service (e.g. Gemini) fails or exceeds budget."""


class CacheError(AdAdderError):
    """Raised when reading or writing cached features fails."""

