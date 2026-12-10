"""SQLite persistence layer for AD.ADDER analysis jobs and recommendations."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from ml.ranking.ranker import RankedAdRecommendation, RejectedCandidateRecord


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobDatabase:
    """Thread-safe SQLite repository for video analysis jobs and results."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    video_filename TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress REAL NOT NULL,
                    message TEXT NOT NULL,
                    video_id TEXT,
                    artifact_dir TEXT,
                    duration_sec REAL,
                    recommendations_json_path TEXT,
                    recommendations_csv_path TEXT,
                    summary_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    rank INTEGER NOT NULL,
                    candidate_id INTEGER NOT NULL,
                    recommended_timestamp_sec REAL NOT NULL,
                    insertion_window_start_sec REAL NOT NULL,
                    insertion_window_end_sec REAL NOT NULL,
                    estimated_reveal_sec REAL NOT NULL,
                    reveal_proximity_sec REAL NOT NULL,
                    predicted_event TEXT NOT NULL,
                    event_probability REAL NOT NULL,
                    anticipation_score REAL NOT NULL,
                    opportunity_probability REAL NOT NULL,
                    opportunity_category TEXT NOT NULL,
                    interruption_risk_score REAL NOT NULL,
                    interruption_risk_category TEXT NOT NULL,
                    final_opportunity_score REAL NOT NULL,
                    explanation TEXT NOT NULL,
                    model_provenance_json TEXT NOT NULL,
                    preview_clip_path TEXT,
                    advisor_note TEXT,
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS rejected_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    candidate_id INTEGER NOT NULL,
                    recommended_timestamp_sec REAL NOT NULL,
                    estimated_reveal_sec REAL NOT NULL,
                    predicted_event TEXT NOT NULL,
                    opportunity_probability REAL NOT NULL,
                    interruption_risk_score REAL NOT NULL,
                    rejection_reason TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );
                """
            )

    def create_job(self, job_id: str, video_filename: str, video_path: Path) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, video_filename, video_path, status, stage, progress,
                    message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    video_filename,
                    str(video_path),
                    "queued",
                    "queued",
                    0.0,
                    "Queued for analysis",
                    now,
                    now,
                ),
            )

    def update_progress(
        self,
        job_id: str,
        status: str,
        stage: str,
        progress: float,
        message: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, stage = ?, progress = ?, message = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (status, stage, float(progress), message, _utc_now(), job_id),
            )

    def save_completion(
        self,
        job_id: str,
        video_id: str,
        artifact_dir: str,
        duration_sec: float,
        recommendations_json_path: str,
        recommendations_csv_path: str,
        summary_payload: dict[str, Any],
        recommendations: list[RankedAdRecommendation],
        rejected_candidates: list[RejectedCandidateRecord],
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute("DELETE FROM recommendations WHERE job_id = ?", (job_id,))
            conn.execute("DELETE FROM rejected_candidates WHERE job_id = ?", (job_id,))

            for rec in recommendations:
                conn.execute(
                    """
                    INSERT INTO recommendations (
                        job_id, rank, candidate_id, recommended_timestamp_sec,
                        insertion_window_start_sec, insertion_window_end_sec,
                        estimated_reveal_sec, reveal_proximity_sec, predicted_event,
                        event_probability, anticipation_score, opportunity_probability,
                        opportunity_category, interruption_risk_score,
                        interruption_risk_category, final_opportunity_score,
                        explanation, model_provenance_json, preview_clip_path, advisor_note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        rec.rank,
                        rec.candidate_id,
                        rec.recommended_timestamp_sec,
                        rec.insertion_window_start_sec,
                        rec.insertion_window_end_sec,
                        rec.estimated_reveal_sec,
                        rec.reveal_proximity_sec,
                        rec.predicted_event,
                        rec.event_probability,
                        rec.anticipation_score,
                        rec.opportunity_probability,
                        rec.opportunity_category,
                        rec.interruption_risk_score,
                        rec.interruption_risk_category,
                        rec.final_opportunity_score,
                        rec.explanation,
                        json.dumps(rec.model_provenance),
                        rec.preview_clip_path,
                        rec.advisor_note,
                    ),
                )

            for rej in rejected_candidates:
                conn.execute(
                    """
                    INSERT INTO rejected_candidates (
                        job_id, candidate_id, recommended_timestamp_sec,
                        estimated_reveal_sec, predicted_event, opportunity_probability,
                        interruption_risk_score, rejection_reason, detail
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        rej.candidate_id,
                        rej.recommended_timestamp_sec,
                        rej.estimated_reveal_sec,
                        rej.predicted_event,
                        rej.opportunity_probability,
                        rej.interruption_risk_score,
                        rej.rejection_reason,
                        rej.detail,
                    ),
                )

            conn.execute(
                """
                UPDATE jobs
                SET status = ?, stage = ?, progress = ?, message = ?,
                    video_id = ?, artifact_dir = ?, duration_sec = ?,
                    recommendations_json_path = ?, recommendations_csv_path = ?,
                    summary_json = ?, error = NULL, updated_at = ?
                WHERE job_id = ?
                """,
                (
                    "completed",
                    "completed",
                    1.0,
                    "Analysis completed",
                    video_id,
                    artifact_dir,
                    duration_sec,
                    recommendations_json_path,
                    recommendations_csv_path,
                    json.dumps(summary_payload),
                    now,
                    job_id,
                ),
            )

    def mark_failed(self, job_id: str, error_msg: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, stage = ?, message = ?, error = ?, updated_at = ?
                WHERE job_id = ?
                """,
                ("failed", "failed", "Analysis failed", error_msg, _utc_now(), job_id),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            job = dict(row)
            recs = conn.execute(
                "SELECT * FROM recommendations WHERE job_id = ? ORDER BY rank ASC", (job_id,)
            ).fetchall()
            rejs = conn.execute(
                "SELECT * FROM rejected_candidates WHERE job_id = ? ORDER BY id ASC", (job_id,)
            ).fetchall()

            parsed_recs = []
            for r in recs:
                d = dict(r)
                d["model_provenance"] = json.loads(d.pop("model_provenance_json", "{}"))
                parsed_recs.append(d)

            job["recommendations"] = parsed_recs
            job["rejected_candidates"] = [dict(x) for x in rejs]
            job["summary"] = json.loads(job.pop("summary_json")) if job.get("summary_json") else None
            return job

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT job_id, video_filename, status, stage, progress, message,
                       duration_sec, created_at, updated_at
                FROM jobs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

