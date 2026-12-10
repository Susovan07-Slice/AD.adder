"""Phase 10 integration tests for FastAPI backend, SQLite persistence, and Streamlit helpers."""

from __future__ import annotations

import csv
import io
import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.database import JobDatabase
from backend.app.main import create_app
from frontend.app import (
    build_timeline_dataframe,
    format_timestamp,
    recommendations_to_csv_bytes,
)
from ml.core.config import load_config
from ml.core.paths import find_executable


def _make_test_mp4(target: Path) -> Path:
    ffmpeg_bin = find_executable("ffmpeg")
    assert ffmpeg_bin is not None
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=5:r=15",
            "-an",
            "-c:v",
            "mpeg4",
            str(target),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return target


def _isolated_config(tmp_path: Path):
    cfg = load_config()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.cache_dir = tmp_path / "cache"
    cfg.paths.database_path = tmp_path / "data" / "ad_adder.db"
    cfg.video.sparse_interval_sec = 2.0
    cfg.video.dense_interval_sec = 0.75
    cfg.audio.whisper_model_size = "tiny"
    cfg.candidates.window_pre_sec = 1.5
    cfg.candidates.window_post_sec = 1.5
    cfg.ranking.min_opportunity_score = 0.0
    cfg.ranking.min_ad_spacing_sec = 2.0
    return cfg


def test_health_and_upload_validation(tmp_path: Path) -> None:
    app = create_app(_isolated_config(tmp_path))
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        bad_ext = client.post(
            "/api/v1/videos/analyze",
            files={"file": ("clip.avi", b"not-valid", "video/avi")},
        )
        assert bad_ext.status_code == 400

        empty_mp4 = client.post(
            "/api/v1/videos/analyze",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert empty_mp4.status_code == 400


def test_full_api_job_lifecycle_sqlite_and_exports(tmp_path: Path) -> None:
    cfg = _isolated_config(tmp_path)
    mp4_path = _make_test_mp4(tmp_path / "api_sample.mp4")
    app = create_app(cfg)

    with TestClient(app) as client:
        with mp4_path.open("rb") as fh:
            resp = client.post(
                "/api/v1/videos/analyze",
                files={"file": ("../../traversal_test.mp4", fh, "video/mp4")},
                data={"min_ad_spacing_sec": "2.0", "min_opportunity_score": "0.0"},
            )
        assert resp.status_code == 202, resp.text
        created = resp.json()
        job_id = created["job_id"]
        assert created["video_filename"] == "traversal_test.mp4"

        # Wait deterministically for background worker completion
        app.state.job_manager.wait_for_job(job_id, timeout=180.0)

        detail = client.get(f"/api/v1/jobs/{job_id}")
        assert detail.status_code == 200
        job_data = detail.json()
        assert job_data["status"] == "completed"
        assert len(job_data["recommendations"]) >= 1

        jobs_list = client.get("/api/v1/jobs")
        assert jobs_list.status_code == 200
        assert any(j["job_id"] == job_id for j in jobs_list.json())

        # JSON & CSV downloads
        exp_json = client.get(f"/api/v1/jobs/{job_id}/export/json")
        assert exp_json.status_code == 200
        assert exp_json.json()["recommendation_count"] >= 1

        exp_csv = client.get(f"/api/v1/jobs/{job_id}/export/csv")
        assert exp_csv.status_code == 200
        rows = list(csv.DictReader(io.StringIO(exp_csv.text)))
        assert len(rows) >= 1

        # Preview clip download & path traversal rejection
        clip_path = job_data["recommendations"][0]["preview_clip_path"]
        assert clip_path is not None
        clip_resp = client.get(f"/api/v1/jobs/{job_id}/clips/{Path(clip_path).name}")
        assert clip_resp.status_code == 200
        assert len(clip_resp.content) > 0

        missing_clip = client.get(f"/api/v1/jobs/{job_id}/clips/nonexistent.mp4")
        assert missing_clip.status_code == 404

    # Verify SQLite persistence independently
    reopened_db = JobDatabase(cfg.paths.database_path)
    persisted = reopened_db.get_job(job_id)
    assert persisted is not None
    assert persisted["status"] == "completed"
    assert len(persisted["recommendations"]) >= 1


def test_streamlit_dashboard_helpers() -> None:
    assert format_timestamp(75.5) == "01:15.5"
    sample_recs = [
        {
            "rank": 1,
            "candidate_id": 0,
            "recommended_timestamp_sec": 40.0,
            "insertion_window_start_sec": 37.0,
            "insertion_window_end_sec": 42.0,
            "estimated_reveal_sec": 44.0,
            "reveal_proximity_sec": 4.0,
            "predicted_event": "unboxing_reveal",
            "event_probability": 0.9,
            "anticipation_score": 0.88,
            "opportunity_probability": 0.85,
            "opportunity_category": "prime_pre_reveal",
            "interruption_risk_score": 0.12,
            "interruption_risk_category": "safe",
            "final_opportunity_score": 0.80,
            "preview_clip_path": "",
            "explanation": "Pre-reveal pause",
        }
    ]
    df = build_timeline_dataframe(sample_recs)
    assert len(df) == 1
    assert df.iloc[0]["insert_ts"] == 40.0
    assert df.iloc[0]["reveal_ts"] == 44.0

    csv_bytes = recommendations_to_csv_bytes(sample_recs)
    parsed = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert len(parsed) == 1
    assert parsed[0]["predicted_event"] == "unboxing_reveal"

