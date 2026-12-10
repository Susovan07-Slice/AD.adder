"""Stage 1 audio processing and speech transcription orchestrator with caching."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml.audio_processing.acoustic_features import (
    AcousticFeaturesResult,
    AcousticWindow,
    extract_acoustic_features,
)
from ml.audio_processing.transcriber import (
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
    transcribe_audio,
)
from ml.core.config import AppConfig
from ml.core.device import DeviceManager
from ml.core.logging import get_logger
from ml.core.paths import compute_config_hash


@dataclass(frozen=True)
class AudioProcessingArtifacts:
    """Outputs and cache status produced by Phase 3 audio & ASR processing."""

    video_id: str
    artifact_dir: str
    cache_hit: bool
    processing_time_sec: float
    acoustic_features: AcousticFeaturesResult
    transcript: TranscriptResult

    def to_dict(self) -> dict[str, Any]:
        """Serialize Stage 1 audio summary to a JSON-compatible dictionary."""
        return {
            "video_id": self.video_id,
            "artifact_dir": self.artifact_dir,
            "cache_hit": self.cache_hit,
            "processing_time_sec": self.processing_time_sec,
            "has_audio": self.acoustic_features.has_audio,
            "acoustic_window_count": len(self.acoustic_features.windows),
            "transcript_segment_count": len(self.transcript.segments),
            "language": self.transcript.language,
            "asr_device": self.transcript.device_used,
            "asr_compute_type": self.transcript.compute_type_used,
        }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_acoustic_npz(path: Path, acoustic: AcousticFeaturesResult) -> None:
    if not acoustic.windows:
        np.savez_compressed(path, data=np.empty((0, 9), dtype=np.float32))
        return
    matrix = np.array(
        [
            [
                w.start_sec,
                w.end_sec,
                w.rms_energy,
                w.rms_delta,
                w.onset_strength,
                w.spectral_centroid,
                w.spectral_flux,
                w.zero_crossing_rate,
                w.buildup_cue,
            ]
            for w in acoustic.windows
        ],
        dtype=np.float32,
    )
    np.savez_compressed(path, data=matrix)


def run_audio_processing(
    video_id: str,
    artifact_dir: Path,
    audio_wav_path: Path | None,
    has_audio: bool,
    cfg: AppConfig,
    device_manager: DeviceManager | None = None,
    force_recompute: bool = False,
) -> AudioProcessingArtifacts:
    """Run chunked acoustic analysis and Faster-Whisper ASR with disk caching."""
    t0 = time.perf_counter()
    artifact_dir = artifact_dir.resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger("ad_adder.audio_processing", log_file=artifact_dir / "analysis.log")
    dm = device_manager or DeviceManager(
        requested_device=cfg.runtime.device,
        use_mixed_precision=cfg.runtime.use_mixed_precision,
        gpu_batch_size=cfg.runtime.gpu_batch_size,
        cpu_batch_size=cfg.runtime.cpu_batch_size,
    )

    audio_cfg = {
        "has_audio": has_audio,
        "chunk_duration_sec": cfg.audio.chunk_duration_sec,
        "hop_duration_sec": cfg.audio.hop_duration_sec,
        "whisper_model_size": cfg.audio.whisper_model_size,
        "whisper_compute_type": cfg.audio.whisper_compute_type,
    }
    cfg_hash = compute_config_hash(audio_cfg)

    manifest_path = artifact_dir / "audio_manifest.json"
    acoustic_json_path = artifact_dir / "audio_features.json"
    acoustic_npz_path = artifact_dir / "audio_features.npz"
    transcript_json_path = artifact_dir / "transcript.json"

    if (
        cfg.features.enable_feature_cache
        and not force_recompute
        and manifest_path.exists()
        and acoustic_json_path.exists()
        and transcript_json_path.exists()
    ):
        manifest = _read_json(manifest_path)
        if manifest.get("video_id") == video_id and manifest.get("config_hash") == cfg_hash:
            ac_raw = _read_json(acoustic_json_path)
            tr_raw = _read_json(transcript_json_path)
            acoustic = AcousticFeaturesResult(
                has_audio=ac_raw["has_audio"],
                sample_rate=ac_raw["sample_rate"],
                duration_sec=ac_raw["duration_sec"],
                hop_duration_sec=ac_raw["hop_duration_sec"],
                chunk_duration_sec=ac_raw["chunk_duration_sec"],
                windows=[AcousticWindow(**w) for w in ac_raw["windows"]],
            )
            transcript = TranscriptResult(
                has_audio=tr_raw["has_audio"],
                model_size=tr_raw["model_size"],
                device_used=tr_raw["device_used"],
                compute_type_used=tr_raw["compute_type_used"],
                language=tr_raw["language"],
                language_probability=tr_raw["language_probability"],
                duration_sec=tr_raw["duration_sec"],
                segments=[
                    TranscriptSegment(
                        segment_index=s["segment_index"],
                        start_sec=s["start_sec"],
                        end_sec=s["end_sec"],
                        text=s["text"],
                        avg_logprob=s["avg_logprob"],
                        no_speech_prob=s["no_speech_prob"],
                        words=[TranscriptWord(**w) for w in s.get("words", [])],
                    )
                    for s in tr_raw["segments"]
                ],
            )
            elapsed = round(time.perf_counter() - t0, 4)
            logger.info(
                "Loaded cached audio features and transcript",
                extra={"extra_fields": {"video_id": video_id[:16], "elapsed_sec": elapsed}},
            )
            return AudioProcessingArtifacts(
                video_id=video_id,
                artifact_dir=str(artifact_dir),
                cache_hit=True,
                processing_time_sec=elapsed,
                acoustic_features=acoustic,
                transcript=transcript,
            )

    logger.info(
        "Starting Phase 3 audio processing and ASR",
        extra={"extra_fields": {"video_id": video_id[:16], "has_audio": has_audio}},
    )

    acoustic = extract_acoustic_features(
        audio_wav_path=audio_wav_path,
        has_audio=has_audio,
        chunk_duration_sec=cfg.audio.chunk_duration_sec,
        hop_duration_sec=cfg.audio.hop_duration_sec,
    )
    _write_json(acoustic_json_path, acoustic.to_dict())
    _save_acoustic_npz(acoustic_npz_path, acoustic)

    weights_dir = cfg.paths.models_dir / "weights" / "faster_whisper"
    transcript = transcribe_audio(
        audio_wav_path=audio_wav_path,
        device_manager=dm,
        model_size=cfg.audio.whisper_model_size,
        requested_compute_type=cfg.audio.whisper_compute_type,
        has_audio=has_audio,
        download_root=weights_dir,
    )
    _write_json(transcript_json_path, transcript.to_dict())

    _write_json(
        manifest_path,
        {
            "video_id": video_id,
            "config_hash": cfg_hash,
            "audio_config": audio_cfg,
        },
    )

    elapsed = round(time.perf_counter() - t0, 4)
    logger.info(
        "Completed Phase 3 audio processing",
        extra={
            "extra_fields": {
                "video_id": video_id[:16],
                "elapsed_sec": elapsed,
                "windows": len(acoustic.windows),
                "segments": len(transcript.segments),
                "asr_device": transcript.device_used,
            }
        },
    )

    return AudioProcessingArtifacts(
        video_id=video_id,
        artifact_dir=str(artifact_dir),
        cache_hit=False,
        processing_time_sec=elapsed,
        acoustic_features=acoustic,
        transcript=transcript,
    )

