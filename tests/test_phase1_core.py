"""Phase 1 unit tests for configuration, device fallback, logging, paths, and advisor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ml.core.config import load_config
from ml.core.device import DeviceManager
from ml.core.exceptions import ConfigurationError, VideoValidationError
from ml.core.logging import get_logger
from ml.core.paths import (
    compute_config_hash,
    compute_file_sha256,
    find_executable,
    get_video_artifact_dir,
    safe_temp_dir,
    validate_video_path,
)
from ml.services.advisor import LocalAdvisor, VideoUnderstandingAdvisor


def test_load_default_config_and_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AD_ADDER_DEVICE", raising=False)
    monkeypatch.delenv("AD_ADDER_ENABLE_GEMINI", raising=False)
    empty_env = tmp_path / ".env.empty"
    empty_env.write_text("", encoding="utf-8")

    cfg = load_config(env_path=empty_env)
    assert cfg.project.name == "AD.ADDER"
    assert cfg.gemini.enabled is False
    assert cfg.video.supported_extensions == [".mp4", ".mov"]
    assert cfg.paths.cache_dir.is_absolute()
    assert cfg.ranking.min_ad_spacing_sec == 180.0


def test_config_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AD_ADDER_DEVICE", "cpu")
    monkeypatch.setenv("AD_ADDER_ENABLE_GEMINI", "true")
    empty_env = tmp_path / ".env.empty"
    empty_env.write_text("", encoding="utf-8")

    cfg = load_config(env_path=empty_env)
    assert cfg.runtime.device == "cpu"
    assert cfg.gemini.enabled is True


def test_missing_config_raises_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_config(config_path=tmp_path / "does_not_exist.yaml")


def test_device_manager_cpu_fallback() -> None:
    dm = DeviceManager(
        requested_device="cpu",
        use_mixed_precision=True,
        gpu_batch_size=32,
        cpu_batch_size=6,
    )
    assert dm.info.device_type == "cpu"
    assert dm.info.use_mixed_precision is False
    assert dm.info.recommended_batch_size == 6
    assert dm.vram_allocated_mb() == 0.0
    with dm.autocast_context():
        tensor = torch.ones((2, 2), device=dm.torch_device)
        assert tensor.sum().item() == 4.0


def test_device_manager_auto_matches_cuda() -> None:
    dm = DeviceManager(requested_device="auto")
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert dm.info.device_type == expected


def test_paths_validation_hashing_and_temp_dir(tmp_path: Path) -> None:
    sample_mp4 = tmp_path / "sample.mp4"
    sample_mp4.write_bytes(b"fake-mp4-bytes")
    validated = validate_video_path(sample_mp4, [".mp4", ".mov"])
    assert validated == sample_mp4.resolve()

    digest1 = compute_file_sha256(sample_mp4)
    digest2 = compute_file_sha256(sample_mp4)
    assert digest1 == digest2
    assert len(digest1) == 64

    artifact_dir = get_video_artifact_dir(tmp_path / "cache", digest1)
    assert artifact_dir.is_dir()

    assert compute_config_hash({"a": 1, "b": 2}) == compute_config_hash({"b": 2, "a": 1})

    empty_mov = tmp_path / "empty.mov"
    empty_mov.write_bytes(b"")
    with pytest.raises(VideoValidationError):
        validate_video_path(empty_mov, [".mp4", ".mov"])

    unsupported = tmp_path / "clip.avi"
    unsupported.write_bytes(b"data")
    with pytest.raises(VideoValidationError):
        validate_video_path(unsupported, [".mp4", ".mov"])

    created_tmp: Path | None = None
    with safe_temp_dir() as td:
        created_tmp = td
        assert td.is_dir()
    assert created_tmp is not None and not created_tmp.exists()


def test_find_ffmpeg_binary() -> None:
    assert find_executable("ffmpeg") is not None


def test_structured_logger_writes_json(tmp_path: Path) -> None:
    log_path = tmp_path / "test.log"
    logger = get_logger("ad_adder.test", level="INFO", log_file=log_path)
    logger.info("phase1 check", extra={"extra_fields": {"stage": "init"}})
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 1
    parsed = json.loads(lines[-1])
    assert parsed["message"] == "phase1 check"
    assert parsed["context"]["stage"] == "init"


def test_local_advisor_protocol(tmp_path: Path) -> None:
    advisor = LocalAdvisor()
    assert isinstance(advisor, VideoUnderstandingAdvisor)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"123")
    advice = advisor.describe_candidate_segment(
        clip_path=clip,
        transcript_excerpt="Wait until you see what is inside this box",
        start_sec=10.0,
        end_sec=22.0,
    )
    assert advice.source == "local_fallback"
    assert advice.estimated_cost_usd == 0.0
    assert "10.00s - 22.00s" in advice.event_summary

