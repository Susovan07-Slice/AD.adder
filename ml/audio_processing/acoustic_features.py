"""Chunked acoustic feature extraction using Librosa and SoundFile."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from ml.core.exceptions import MediaProcessingError


@dataclass(frozen=True)
class AcousticWindow:
    """Time-aligned acoustic summary for a single hop window."""

    start_sec: float
    end_sec: float
    rms_energy: float
    rms_delta: float
    onset_strength: float
    spectral_centroid: float
    spectral_flux: float
    zero_crossing_rate: float
    buildup_cue: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize window features to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AcousticFeaturesResult:
    """Complete time-aligned acoustic feature timeline for an audio track."""

    has_audio: bool
    sample_rate: int
    duration_sec: float
    hop_duration_sec: float
    chunk_duration_sec: float
    windows: list[AcousticWindow]

    def to_dict(self) -> dict[str, Any]:
        """Serialize acoustic features result to JSON-compatible dictionary."""
        return {
            "has_audio": self.has_audio,
            "sample_rate": self.sample_rate,
            "duration_sec": self.duration_sec,
            "hop_duration_sec": self.hop_duration_sec,
            "chunk_duration_sec": self.chunk_duration_sec,
            "window_count": len(self.windows),
            "windows": [w.to_dict() for w in self.windows],
        }


def _safe_mean(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    val = float(np.mean(arr))
    return 0.0 if not np.isfinite(val) else val


def extract_acoustic_features(
    audio_wav_path: Path | None,
    has_audio: bool = True,
    chunk_duration_sec: float = 30.0,
    hop_duration_sec: float = 0.5,
) -> AcousticFeaturesResult:
    """Extract chunked Librosa acoustic features without loading full WAV into RAM.

    Processes ``audio_wav_path`` in ``chunk_duration_sec`` blocks and aggregates
    frame-level features into ``hop_duration_sec`` timeline windows anchored to
    the original video timeline.
    """
    if not has_audio or audio_wav_path is None:
        return AcousticFeaturesResult(
            has_audio=False,
            sample_rate=0,
            duration_sec=0.0,
            hop_duration_sec=hop_duration_sec,
            chunk_duration_sec=chunk_duration_sec,
            windows=[],
        )

    if not audio_wav_path.exists():
        raise MediaProcessingError(f"Audio WAV file not found: {audio_wav_path}")
    if chunk_duration_sec <= 0.0 or hop_duration_sec <= 0.0:
        raise MediaProcessingError("chunk_duration_sec and hop_duration_sec must be positive.")

    try:
        with sf.SoundFile(str(audio_wav_path), mode="r") as snd:
            sr = int(snd.samplerate)
            total_frames = int(snd.frames)
            total_duration = total_frames / float(sr) if sr > 0 else 0.0
            if sr <= 0 or total_frames == 0:
                return AcousticFeaturesResult(
                    has_audio=False,
                    sample_rate=sr,
                    duration_sec=0.0,
                    hop_duration_sec=hop_duration_sec,
                    chunk_duration_sec=chunk_duration_sec,
                    windows=[],
                )

            chunk_samples = max(sr, int(round(chunk_duration_sec * sr)))
            hop_samples = max(1, int(round(hop_duration_sec * sr)))
            stft_hop = 512
            stft_n_fft = 2048

            raw_windows: list[dict[str, float]] = []
            prev_rms = 0.0
            chunk_offset_sec = 0.0

            while True:
                block = snd.read(frames=chunk_samples, dtype="float32", always_2d=True)
                if block.shape[0] == 0:
                    break
                # Downmix to mono if stereo
                y = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
                n_samples = y.shape[0]

                # Iterate fixed hop_duration_sec sub-windows inside this chunk
                for start_idx in range(0, n_samples, hop_samples):
                    end_idx = min(n_samples, start_idx + hop_samples)
                    sub = y[start_idx:end_idx]
                    if sub.size == 0:
                        continue

                    win_start = round(chunk_offset_sec + (start_idx / float(sr)), 4)
                    win_end = round(chunk_offset_sec + (end_idx / float(sr)), 4)

                    # Pad very short tail windows so STFT does not warn/fail
                    if sub.size < stft_n_fft:
                        sub_padded = np.pad(sub, (0, stft_n_fft - sub.size))
                    else:
                        sub_padded = sub

                    rms_arr = librosa.feature.rms(
                        y=sub_padded, frame_length=stft_n_fft, hop_length=stft_hop
                    )
                    rms_val = _safe_mean(rms_arr)
                    rms_delta = rms_val - prev_rms
                    prev_rms = rms_val

                    onset_arr = librosa.onset.onset_strength(
                        y=sub_padded, sr=sr, hop_length=stft_hop
                    )
                    onset_val = _safe_mean(onset_arr)

                    centroid_arr = librosa.feature.spectral_centroid(
                        y=sub_padded, sr=sr, n_fft=stft_n_fft, hop_length=stft_hop
                    )
                    centroid_val = _safe_mean(centroid_arr)

                    stft_mag = np.abs(
                        librosa.stft(sub_padded, n_fft=stft_n_fft, hop_length=stft_hop)
                    )
                    if stft_mag.shape[1] > 1:
                        diff = np.maximum(0.0, np.diff(stft_mag, axis=1))
                        flux_val = float(np.mean(np.sqrt(np.sum(diff**2, axis=0))))
                    else:
                        flux_val = 0.0

                    zcr_arr = librosa.feature.zero_crossing_rate(
                        y=sub_padded, frame_length=stft_n_fft, hop_length=stft_hop
                    )
                    zcr_val = _safe_mean(zcr_arr)

                    raw_windows.append(
                        {
                            "start_sec": win_start,
                            "end_sec": win_end,
                            "rms_energy": rms_val,
                            "rms_delta": rms_delta,
                            "onset_strength": onset_val,
                            "spectral_centroid": centroid_val,
                            "spectral_flux": flux_val,
                            "zero_crossing_rate": zcr_val,
                        }
                    )

                chunk_offset_sec += n_samples / float(sr)
    except MediaProcessingError:
        raise
    except Exception as exc:
        raise MediaProcessingError(f"Acoustic feature extraction failed: {exc}") from exc

    if not raw_windows:
        return AcousticFeaturesResult(
            has_audio=True,
            sample_rate=sr,
            duration_sec=round(total_duration, 4),
            hop_duration_sec=hop_duration_sec,
            chunk_duration_sec=chunk_duration_sec,
            windows=[],
        )

    # Normalize positive energy buildup + onset + flux as a heuristic supporting cue
    rms_deltas = np.array([max(0.0, w["rms_delta"]) for w in raw_windows], dtype=np.float32)
    onsets = np.array([w["onset_strength"] for w in raw_windows], dtype=np.float32)
    fluxes = np.array([w["spectral_flux"] for w in raw_windows], dtype=np.float32)

    def _norm(arr: np.ndarray) -> np.ndarray:
        peak = float(np.max(arr)) if arr.size else 0.0
        return arr / peak if peak > 1e-8 else np.zeros_like(arr)

    buildup_arr = 0.45 * _norm(rms_deltas) + 0.35 * _norm(onsets) + 0.20 * _norm(fluxes)

    windows = [
        AcousticWindow(
            start_sec=w["start_sec"],
            end_sec=w["end_sec"],
            rms_energy=round(w["rms_energy"], 6),
            rms_delta=round(w["rms_delta"], 6),
            onset_strength=round(w["onset_strength"], 6),
            spectral_centroid=round(w["spectral_centroid"], 3),
            spectral_flux=round(w["spectral_flux"], 6),
            zero_crossing_rate=round(w["zero_crossing_rate"], 6),
            buildup_cue=round(float(buildup_arr[idx]), 6),
        )
        for idx, w in enumerate(raw_windows)
    ]

    return AcousticFeaturesResult(
        has_audio=True,
        sample_rate=sr,
        duration_sec=round(total_duration, 4),
        hop_duration_sec=hop_duration_sec,
        chunk_duration_sec=chunk_duration_sec,
        windows=windows,
    )

