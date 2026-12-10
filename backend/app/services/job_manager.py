"""Background job orchestration for FastAPI video analysis requests."""

from __future__ import annotations

import re
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

from backend.app.core.database import JobDatabase
from ml.core.config import AppConfig
from ml.core.exceptions import VideoValidationError
from ml.core.logging import get_logger
from ml.ranking import analyze_video_end_to_end


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(raw_name: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal."""
    base = Path(raw_name or "upload.mp4").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or "upload.mp4"


class AnalysisJobManager:
    """Submit and track background AD.ADDER video analysis jobs."""

    def __init__(self, cfg: AppConfig, db: JobDatabase, max_workers: int = 1) -> None:
        self.cfg = cfg
        self.db = db
        self.uploads_dir = (cfg.paths.data_dir / "uploads").resolve()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ad_adder")
        self._futures: dict[str, Future[None]] = {}
        self._logger = get_logger("ad_adder.job_manager")

    def save_upload(self, job_id: str, filename: str, stream: BinaryIO) -> Path:
        """Persist an uploaded MP4/MOV file safely without touching existing files."""
        safe_name = sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        allowed = {e.lower() for e in self.cfg.video.supported_extensions}
        if ext not in allowed:
            raise VideoValidationError(
                f"Unsupported video format '{ext}'. Supported: {sorted(allowed)}"
            )

        job_upload_dir = self.uploads_dir / job_id
        job_upload_dir.mkdir(parents=True, exist_ok=True)
        target_path = job_upload_dir / safe_name

        total_bytes = 0
        with target_path.open("wb") as out_fh:
            while chunk := stream.read(1024 * 1024):
                out_fh.write(chunk)
                total_bytes += len(chunk)

        if total_bytes == 0:
            target_path.unlink(missing_ok=True)
            raise VideoValidationError("Uploaded video file is empty.")

        return target_path

    def submit_job(
        self,
        job_id: str,
        video_filename: str,
        video_path: Path,
        min_ad_spacing_sec: float | None = None,
        max_recommendations: int | None = None,
        min_opportunity_score: float | None = None,
    ) -> None:
        """Create job record and enqueue background execution."""
        self.db.create_job(job_id=job_id, video_filename=video_filename, video_path=video_path)
        fut = self._executor.submit(
            self._execute_job,
            job_id,
            video_path,
            min_ad_spacing_sec,
            max_recommendations,
            min_opportunity_score,
        )
        self._futures[job_id] = fut

    def new_job_id(self) -> str:
        """Return a unique job identifier."""
        return uuid.uuid4().hex

    def wait_for_job(self, job_id: str, timeout: float | None = None) -> None:
        """Block until a submitted job finishes (primarily for tests/CLI)."""
        fut = self._futures.get(job_id)
        if fut is not None:
            fut.result(timeout=timeout)

    def _execute_job(
        self,
        job_id: str,
        video_path: Path,
        min_ad_spacing_sec: float | None,
        max_recommendations: int | None,
        min_opportunity_score: float | None,
    ) -> None:
        run_cfg = self.cfg.model_copy(deep=True)
        if min_ad_spacing_sec is not None:
            run_cfg.ranking.min_ad_spacing_sec = float(min_ad_spacing_sec)
        if max_recommendations is not None:
            run_cfg.ranking.max_recommendations = int(max_recommendations)
        if min_opportunity_score is not None:
            run_cfg.ranking.min_opportunity_score = float(min_opportunity_score)

        self.db.update_progress(job_id, "running", "initializing", 0.05, "Starting analysis")

        def _on_progress(stage: str, pct: float, msg: str) -> None:
            self.db.update_progress(job_id, "running", stage, pct, msg)

        try:
            res = analyze_video_end_to_end(
                video_path=video_path,
                cfg=run_cfg,
                generate_previews=True,
                progress_callback=_on_progress,
            )
            summary_payload = {
                "total_time_sec": res.total_time_sec,
                "device_used": res.device_used,
                "efficiency": res.candidate_artifacts.efficiency.to_dict(),
                "gemini_cost_usd": res.gemini_cost_usd,
                "candidate_count": len(res.candidate_artifacts.candidates),
            }
            self.db.save_completion(
                job_id=job_id,
                video_id=res.video_id,
                artifact_dir=res.artifact_dir,
                duration_sec=res.video_artifacts.metadata.duration_sec,
                recommendations_json_path=res.recommendations_json_path,
                recommendations_csv_path=res.recommendations_csv_path,
                summary_payload=summary_payload,
                recommendations=res.ranking.recommendations,
                rejected_candidates=res.ranking.rejected_candidates,
            )
        except Exception as exc:
            self._logger.exception("Analysis job %s failed", job_id)
            self.db.mark_failed(job_id, str(exc))

    def shutdown(self) -> None:
        """Cleanly shut down worker pool."""
        self._executor.shutdown(wait=False)

