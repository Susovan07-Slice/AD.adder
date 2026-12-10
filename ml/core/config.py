"""Centralized configuration management combining YAML defaults and env vars."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from ml.core.exceptions import ConfigurationError


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent.parent


class ProjectConfig(BaseModel):
    """Top-level project identity and reproducibility settings."""

    name: str = "AD.ADDER"
    version: str = "0.1.0"
    seed: int = 42


class PathsConfig(BaseModel):
    """Relative or absolute project paths resolved against project root."""

    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    cache_dir: Path = Path("data/cache")
    samples_dir: Path = Path("data/samples")
    annotations_dir: Path = Path("data/annotations")
    models_dir: Path = Path("models")
    experiments_dir: Path = Path("experiments")
    logs_dir: Path = Path("logs")
    database_path: Path = Path("data/ad_adder.db")

    def resolve_all(self, root: Path) -> PathsConfig:
        """Return a copy with every relative path anchored at ``root``."""
        resolved = {
            name: (val if val.is_absolute() else (root / val).resolve())
            for name, val in self.model_dump().items()
        }
        return PathsConfig(**resolved)


class RuntimeConfig(BaseModel):
    """Compute runtime and batching settings."""

    device: Literal["auto", "cuda", "cpu"] = "auto"
    use_mixed_precision: bool = True
    gpu_batch_size: int = Field(default=32, ge=1)
    cpu_batch_size: int = Field(default=8, ge=1)
    num_workers: int = Field(default=0, ge=0)


class VideoConfig(BaseModel):
    """Video ingestion, sampling, and preview clip parameters."""

    supported_extensions: list[str] = Field(default_factory=lambda: [".mp4", ".mov"])
    sparse_interval_sec: float = Field(default=3.0, gt=0.0)
    dense_interval_sec: float = Field(default=0.75, gt=0.0)
    target_frame_height: int = Field(default=360, ge=144)
    scene_threshold: float = Field(default=27.0, gt=0.0)
    preview_pre_pad_sec: float = Field(default=8.0, ge=0.0)
    preview_post_pad_sec: float = Field(default=8.0, ge=0.0)


class AudioConfig(BaseModel):
    """Audio extraction, chunking, and Faster-Whisper ASR settings."""

    sample_rate: int = Field(default=16000, ge=8000)
    channels: int = Field(default=1, ge=1, le=2)
    chunk_duration_sec: float = Field(default=30.0, gt=0.0)
    hop_duration_sec: float = Field(default=0.5, gt=0.0)
    whisper_model_size: str = "small"
    whisper_compute_type: Literal["auto", "float16", "int8_float16", "int8"] = "auto"


class FeaturesConfig(BaseModel):
    """Pretrained feature extractor and caching configuration."""

    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    text_encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    enable_feature_cache: bool = True


class CandidatesConfig(BaseModel):
    """Coarse-to-fine candidate generation and Top-K selection settings."""

    window_pre_sec: float = Field(default=12.0, gt=0.0)
    window_post_sec: float = Field(default=8.0, gt=0.0)
    top_k_candidates: int = Field(default=15, ge=1)
    merge_gap_sec: float = Field(default=4.0, ge=0.0)


class RankingConfig(BaseModel):
    """Final ad-placement ranking and spacing constraints."""

    max_recommendations: int = Field(default=8, ge=1)
    min_ad_spacing_sec: float = Field(default=180.0, ge=0.0)
    max_interruption_risk: float = Field(default=0.65, ge=0.0, le=1.0)
    min_opportunity_score: float = Field(default=0.35, ge=0.0, le=1.0)


class GeminiConfig(BaseModel):
    """Optional Gemini video understanding service settings and cost caps."""

    enabled: bool = False
    model: str = "gemini-2.5-flash"
    max_clips_per_video: int = Field(default=5, ge=0)
    max_clip_duration_sec: float = Field(default=20.0, gt=0.0)
    max_estimated_cost_usd_per_video: float = Field(default=0.25, ge=0.0)


class AppConfig(BaseModel):
    """Full validated configuration tree for AD.ADDER."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    candidates: CandidatesConfig = Field(default_factory=CandidatesConfig)
    ranking: RankingConfig = Field(default_factory=RankingConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_config(
    config_path: Path | None = None,
    env_path: Path | None = None,
    project_root: Path | None = None,
) -> AppConfig:
    """Load configuration from YAML and apply environment variable overrides.

    Secrets such as API keys remain in environment variables and are never
    stored inside ``AppConfig``.
    """
    root = (project_root or get_project_root()).resolve()
    resolved_env = env_path or (root / ".env")
    if resolved_env.exists():
        load_dotenv(resolved_env, override=False)

    resolved_cfg = config_path or (root / "configs" / "default.yaml")
    if not resolved_cfg.exists():
        raise ConfigurationError(f"Configuration file not found: {resolved_cfg}")

    try:
        with resolved_cfg.open("r", encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Failed to parse YAML config {resolved_cfg}: {exc}") from exc

    # Explicit environment overrides (never store secret values in config)
    runtime_section = raw.setdefault("runtime", {})
    env_device = os.getenv("AD_ADDER_DEVICE")
    if env_device:
        runtime_section["device"] = env_device.strip().lower()

    gemini_section = raw.setdefault("gemini", {})
    env_gemini_enabled = os.getenv("AD_ADDER_ENABLE_GEMINI")
    if env_gemini_enabled is not None:
        gemini_section["enabled"] = _parse_bool(env_gemini_enabled)

    try:
        cfg = AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid configuration values: {exc}") from exc

    cfg.paths = cfg.paths.resolve_all(root)
    return cfg

