"""Pydantic request and response schemas for the AD.ADDER FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service health and compute device status."""

    status: str
    version: str
    device: str
    cuda_available: bool


class RecommendationSchema(BaseModel):
    """API representation of a ranked advertisement placement recommendation."""

    rank: int
    candidate_id: int
    recommended_timestamp_sec: float
    insertion_window_start_sec: float
    insertion_window_end_sec: float
    estimated_reveal_sec: float
    reveal_proximity_sec: float
    predicted_event: str
    event_probability: float
    anticipation_score: float
    opportunity_probability: float
    opportunity_category: str
    interruption_risk_score: float
    interruption_risk_category: str
    final_opportunity_score: float
    explanation: str
    model_provenance: dict[str, str]
    preview_clip_path: str | None = None
    advisor_note: str | None = None


class RejectedCandidateSchema(BaseModel):
    """API representation of a rejected candidate interval."""

    candidate_id: int
    recommended_timestamp_sec: float
    estimated_reveal_sec: float
    predicted_event: str
    opportunity_probability: float
    interruption_risk_score: float
    rejection_reason: str
    detail: str


class JobSummaryItem(BaseModel):
    """Lightweight job status row for job listing endpoints."""

    job_id: str
    video_filename: str
    status: str
    stage: str
    progress: float
    message: str
    duration_sec: float | None = None
    created_at: str
    updated_at: str


class JobDetailResponse(BaseModel):
    """Full job status, telemetry, and recommendation results."""

    job_id: str
    video_filename: str
    status: str
    stage: str
    progress: float
    message: str
    video_id: str | None = None
    duration_sec: float | None = None
    error: str | None = None
    created_at: str
    updated_at: str
    recommendations: list[RecommendationSchema] = Field(default_factory=list)
    rejected_candidates: list[RejectedCandidateSchema] = Field(default_factory=list)
    summary: dict[str, Any] | None = None

