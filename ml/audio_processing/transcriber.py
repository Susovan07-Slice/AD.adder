"""Speech transcription using Faster-Whisper with Silero VAD and CPU fallback."""

from __future__ import annotations

import gc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import ctranslate2
import librosa
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from ml.core.device import DeviceManager
from ml.core.exceptions import MediaProcessingError
from ml.core.logging import get_logger


@dataclass(frozen=True)
class TranscriptWord:
    """Word-level timestamped ASR token."""

    word: str
    start_sec: float
    end_sec: float
    probability: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize word entry to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class TranscriptSegment:
    """Segment-level timestamped speech utterance."""

    segment_index: int
    start_sec: float
    end_sec: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    words: list[TranscriptWord]

    def to_dict(self) -> dict[str, Any]:
        """Serialize segment entry to a JSON-compatible dictionary."""
        return {
            "segment_index": self.segment_index,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "text": self.text,
            "avg_logprob": self.avg_logprob,
            "no_speech_prob": self.no_speech_prob,
            "words": [w.to_dict() for w in self.words],
        }


@dataclass(frozen=True)
class TranscriptResult:
    """Full timestamped ASR output anchored to the original video timeline."""

    has_audio: bool
    model_size: str
    device_used: str
    compute_type_used: str
    language: str | None
    language_probability: float
    duration_sec: float
    segments: list[TranscriptSegment]

    def to_dict(self) -> dict[str, Any]:
        """Serialize full transcript to a JSON-compatible dictionary."""
        return {
            "has_audio": self.has_audio,
            "model_size": self.model_size,
            "device_used": self.device_used,
            "compute_type_used": self.compute_type_used,
            "language": self.language,
            "language_probability": self.language_probability,
            "duration_sec": self.duration_sec,
            "segment_count": len(self.segments),
            "segments": [s.to_dict() for s in self.segments],
        }


def _resolve_whisper_target(
    device_manager: DeviceManager,
    requested_compute_type: str,
) -> tuple[str, str]:
    """Select target device and compute_type for Faster-Whisper."""
    if device_manager.info.device_type == "cuda" and ctranslate2.get_cuda_device_count() > 0:
        if requested_compute_type == "auto":
            return "cuda", "int8_float16"
        return "cuda", requested_compute_type
    if requested_compute_type in {"auto", "float16", "int8_float16"}:
        return "cpu", "int8"
    return "cpu", requested_compute_type


def _load_whisper_audio(audio_wav_path: Path, target_sr: int = 16000) -> np.ndarray:
    """Load WAV as mono float32 at 16 kHz, bypassing PyAV metadata_errors issues."""
    audio, sr = sf.read(str(audio_wav_path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    if sr != target_sr and mono.size > 0:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _run_whisper_once(
    audio_input: np.ndarray | Path,
    model_size: str,
    device: str,
    compute_type: str,
    download_root: Path | None,
    vad_filter: bool,
    word_timestamps: bool,
    beam_size: int,
) -> TranscriptResult:
    model: WhisperModel | None = None
    try:
        model = WhisperModel(
            model_size_or_path=model_size,
            device=device,
            compute_type=compute_type,
            download_root=str(download_root) if download_root else None,
        )
        audio_arg: str | np.ndarray = (
            str(audio_input) if isinstance(audio_input, Path) else audio_input
        )
        segments_iter, info = model.transcribe(
            audio_arg,
            beam_size=beam_size,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
        )
        parsed_segments: list[TranscriptSegment] = []
        for idx, seg in enumerate(segments_iter):
            words = [
                TranscriptWord(
                    word=w.word.strip(),
                    start_sec=round(float(w.start), 3),
                    end_sec=round(float(w.end), 3),
                    probability=round(float(w.probability), 4),
                )
                for w in (seg.words or [])
            ]
            parsed_segments.append(
                TranscriptSegment(
                    segment_index=idx,
                    start_sec=round(float(seg.start), 3),
                    end_sec=round(float(seg.end), 3),
                    text=seg.text.strip(),
                    avg_logprob=round(float(seg.avg_logprob), 4),
                    no_speech_prob=round(float(seg.no_speech_prob), 4),
                    words=words,
                )
            )
        return TranscriptResult(
            has_audio=True,
            model_size=model_size,
            device_used=device,
            compute_type_used=compute_type,
            language=info.language,
            language_probability=round(float(info.language_probability), 4),
            duration_sec=round(float(info.duration), 4),
            segments=parsed_segments,
        )
    finally:
        if model is not None:
            del model
        gc.collect()


def transcribe_audio(
    audio_wav_path: Path | None,
    device_manager: DeviceManager,
    model_size: str = "small",
    requested_compute_type: str = "auto",
    has_audio: bool = True,
    download_root: Path | None = None,
    vad_filter: bool = True,
    word_timestamps: bool = True,
    beam_size: int = 5,
) -> TranscriptResult:
    """Transcribe WAV audio with Faster-Whisper and automatic CPU fallback."""
    if not has_audio or audio_wav_path is None:
        return TranscriptResult(
            has_audio=False,
            model_size=model_size,
            device_used="none",
            compute_type_used="none",
            language=None,
            language_probability=0.0,
            duration_sec=0.0,
            segments=[],
        )

    if not audio_wav_path.exists():
        raise MediaProcessingError(f"Audio WAV file not found for transcription: {audio_wav_path}")

    logger = get_logger("ad_adder.transcriber")
    device, compute_type = _resolve_whisper_target(device_manager, requested_compute_type)
    audio_array = _load_whisper_audio(audio_wav_path)

    try:
        result = _run_whisper_once(
            audio_input=audio_array,
            model_size=model_size,
            device=device,
            compute_type=compute_type,
            download_root=download_root,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            beam_size=beam_size,
        )
        device_manager.clear_cache()
        return result
    except Exception as exc:
        if device == "cuda":
            logger.warning(
                "Faster-Whisper CUDA execution failed (%s); falling back to CPU int8.",
                exc,
            )
            device_manager.clear_cache()
            try:
                return _run_whisper_once(
                    audio_input=audio_array,
                    model_size=model_size,
                    device="cpu",
                    compute_type="int8",
                    download_root=download_root,
                    vad_filter=vad_filter,
                    word_timestamps=word_timestamps,
                    beam_size=beam_size,
                )
            except Exception as cpu_exc:
                raise MediaProcessingError(
                    f"Faster-Whisper CPU fallback also failed: {cpu_exc}"
                ) from cpu_exc
        raise MediaProcessingError(f"Faster-Whisper transcription failed: {exc}") from exc

