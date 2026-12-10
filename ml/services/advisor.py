"""Optional external video understanding service interface and local fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class CandidateAdvice:
    """Structured segment-level analysis returned by an advisor service."""

    event_summary: str
    curiosity_cue: str
    suggested_risk_note: str
    source: str
    estimated_cost_usd: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)


@runtime_checkable
class VideoUnderstandingAdvisor(Protocol):
    """Protocol for optional segment-only video understanding advisors.

    Implementations must never act as the final ad-placement decision engine
    and must only inspect short trimmed candidate segments when enabled.
    """

    @property
    def name(self) -> str:
        """Identifier of the advisor implementation."""
        ...

    def describe_candidate_segment(
        self,
        clip_path: Path,
        transcript_excerpt: str,
        start_sec: float,
        end_sec: float,
    ) -> CandidateAdvice:
        """Analyze a short candidate sub-clip and return structured cues."""
        ...


class LocalAdvisor:
    """Default zero-cost offline advisor fallback."""

    @property
    def name(self) -> str:
        return "local_fallback"

    def describe_candidate_segment(
        self,
        clip_path: Path,
        transcript_excerpt: str,
        start_sec: float,
        end_sec: float,
    ) -> CandidateAdvice:
        """Return a deterministic offline summary based on local inputs."""
        excerpt = transcript_excerpt.strip()
        summary = (
            f"Candidate window [{start_sec:.2f}s - {end_sec:.2f}s]"
            + (f" with transcript cue: '{excerpt[:120]}'" if excerpt else " (visual/audio cue)")
        )
        return CandidateAdvice(
            event_summary=summary,
            curiosity_cue="local_multimodal_pending",
            suggested_risk_note="requires_local_risk_model",
            source=self.name,
            estimated_cost_usd=0.0,
            metadata={"clip_exists": clip_path.exists()},
        )

