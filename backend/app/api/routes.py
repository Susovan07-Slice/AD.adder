"""FastAPI REST endpoints for AD.ADDER video analysis and recommendation retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse

from backend.app.schemas.analysis import (
    HealthResponse,
    JobDetailResponse,
    JobSummaryItem,
)
from backend.app.services.job_manager import AnalysisJobManager, sanitize_filename
from ml.core.device import DeviceManager
from ml.core.exceptions import VideoValidationError


router = APIRouter()


def get_job_manager(request: Request) -> AnalysisJobManager:
    """Retrieve the shared ``AnalysisJobManager`` from FastAPI app state."""
    return request.app.state.job_manager


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health_check(manager: AnalysisJobManager = Depends(get_job_manager)) -> HealthResponse:
    """Return service health and compute device capabilities."""
    dm = DeviceManager(requested_device=manager.cfg.runtime.device)
    return HealthResponse(
        status="ok",
        version=manager.cfg.project.version,
        device=dm.info.device_type,
        cuda_available=dm.info.cuda_available,
    )


@router.post(
    "/api/v1/videos/analyze",
    response_model=JobDetailResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["analysis"],
)
def analyze_video(
    file: UploadFile = File(...),
    min_ad_spacing_sec: float | None = Form(default=None, ge=0.0),
    max_recommendations: int | None = Form(default=None, ge=1, le=50),
    min_opportunity_score: float | None = Form(default=None, ge=0.0, le=1.0),
    manager: AnalysisJobManager = Depends(get_job_manager),
) -> JobDetailResponse:
    """Upload a local MP4/MOV video and enqueue background Stages 1-6 analysis."""
    job_id = manager.new_job_id()
    safe_name = sanitize_filename(file.filename or "upload.mp4")
    try:
        saved_path = manager.save_upload(job_id=job_id, filename=safe_name, stream=file.file)
    except VideoValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        file.file.close()

    manager.submit_job(
        job_id=job_id,
        video_filename=safe_name,
        video_path=saved_path,
        min_ad_spacing_sec=min_ad_spacing_sec,
        max_recommendations=max_recommendations,
        min_opportunity_score=min_opportunity_score,
    )
    job = manager.db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=500, detail="Failed to initialize job record.")
    return JobDetailResponse(**job)


@router.get("/api/v1/jobs", response_model=list[JobSummaryItem], tags=["jobs"])
def list_jobs(
    limit: int = 50,
    manager: AnalysisJobManager = Depends(get_job_manager),
) -> list[JobSummaryItem]:
    """List recent video analysis jobs."""
    rows = manager.db.list_jobs(limit=max(1, min(limit, 200)))
    return [JobSummaryItem(**row) for row in rows]


@router.get("/api/v1/jobs/{job_id}", response_model=JobDetailResponse, tags=["jobs"])
def get_job_detail(
    job_id: str,
    manager: AnalysisJobManager = Depends(get_job_manager),
) -> JobDetailResponse:
    """Retrieve live progress, recommendations, and rejected candidates for a job."""
    job = manager.db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return JobDetailResponse(**job)


@router.get("/api/v1/jobs/{job_id}/export/{fmt}", tags=["export"])
def export_job_recommendations(
    job_id: str,
    fmt: Literal["json", "csv"],
    manager: AnalysisJobManager = Depends(get_job_manager),
) -> FileResponse:
    """Download recommendations in JSON or CSV format."""
    job = manager.db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    if job["status"] != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job {job_id} is '{job['status']}', not completed.",
        )

    key = "recommendations_json_path" if fmt == "json" else "recommendations_csv_path"
    target = Path(job.get(key) or "")
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Export file missing for format '{fmt}'.")

    media_type = "application/json" if fmt == "json" else "text/csv"
    return FileResponse(
        path=str(target),
        media_type=media_type,
        filename=f"{job_id}_recommendations.{fmt}",
    )


@router.get("/api/v1/jobs/{job_id}/clips/{clip_name}", tags=["media"])
def download_preview_clip(
    job_id: str,
    clip_name: str,
    manager: AnalysisJobManager = Depends(get_job_manager),
) -> FileResponse:
    """Stream an exported preview clip inside the job's previews directory."""
    job = manager.db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    if not job.get("artifact_dir"):
        raise HTTPException(status_code=409, detail="Job artifacts are not available yet.")

    previews_dir = (Path(job["artifact_dir"]) / "previews").resolve()
    safe_clip = sanitize_filename(clip_name)
    clip_path = (previews_dir / safe_clip).resolve()

    if not clip_path.is_relative_to(previews_dir) or not clip_path.exists():
        raise HTTPException(status_code=404, detail=f"Preview clip not found: {safe_clip}")

    return FileResponse(path=str(clip_path), media_type="video/mp4", filename=safe_clip)

