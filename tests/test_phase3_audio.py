"""Phase 3 tests for chunked Librosa acoustic features, Faster-Whisper ASR, fallback, and caching."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from ml.audio_processing import (
    extract_acoustic_features,
    run_audio_processing,
    transcribe_audio,
)
from ml.core.config import load_config
from ml.core.device import DeviceManager
from ml.core.paths import find_executable


def _write_dynamic_test_wav(wav_path: Path, sr: int = 16000) -> Path:
    """Create a 5-second mono WAV: 2s quiet, 1.5s rising ramp + clicks, 1.5s loud burst."""
    t_quiet = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    quiet = 0.01 * np.sin(2 * np.pi * 220 * t_quiet)

    t_ramp = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    envelope = np.linspace(0.02, 0.45, t_ramp.size)
    ramp = envelope * np.sin(2 * np.pi * 440 * t_ramp)
    # Add sharp transient clicks to exercise onset_strength and spectral_flux
    for click_idx in range(0, ramp.size, int(sr * 0.25)):
        ramp[click_idx : click_idx + 80] += 0.35

    t_loud = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    loud = 0.65 * np.sin(2 * np.pi * 880 * t_loud)

    audio = np.concatenate([quiet, ramp, loud]).astype(np.float32)
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")
    return wav_path


def _try_synthesize_speech_wav(wav_path: Path) -> bool:
    """Attempt offline Windows SAPI speech synthesis for live ASR integration testing."""
    if sys.platform != "win32":
        return False
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{str(wav_path)}'); "
        "$s.Speak('Wait until you see what is inside this mystery box right now'); "
        "$s.Dispose()"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 1000


def test_chunked_acoustic_features_energy_buildup(tmp_path: Path) -> None:
    wav_path = _write_dynamic_test_wav(tmp_path / "dynamic.wav")
    # Force multiple 2.0s chunks so chunk boundary continuity is verified
    res = extract_acoustic_features(
        audio_wav_path=wav_path,
        has_audio=True,
        chunk_duration_sec=2.0,
        hop_duration_sec=0.5,
    )
    assert res.has_audio is True
    assert res.sample_rate == 16000
    assert res.duration_sec == pytest.approx(5.0, abs=0.05)
    assert len(res.windows) == 10  # 5.0s / 0.5s

    quiet_rms = np.mean([w.rms_energy for w in res.windows[:4]])
    loud_rms = np.mean([w.rms_energy for w in res.windows[-3:]])
    assert loud_rms > quiet_rms * 5.0

    max_buildup_ramp = max(w.buildup_cue for w in res.windows[4:8])
    assert max_buildup_ramp > 0.2


def test_no_audio_handled_gracefully() -> None:
    ac = extract_acoustic_features(audio_wav_path=None, has_audio=False)
    assert ac.has_audio is False
    assert ac.windows == []

    dm = DeviceManager(requested_device="cpu")
    tr = transcribe_audio(audio_wav_path=None, device_manager=dm, has_audio=False)
    assert tr.has_audio is False
    assert tr.segments == []


def test_transcriber_cuda_to_cpu_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav_path = _write_dynamic_test_wav(tmp_path / "fallback.wav")
    calls: list[tuple[str, str]] = []

    class FakeModel:
        def __init__(self, model_size_or_path, device, compute_type, **kwargs):
            calls.append((device, compute_type))
            if device == "cuda":
                raise RuntimeError("Simulated missing cuDNN DLL")

        def transcribe(self, audio_path, **kwargs):
            seg = SimpleNamespace(
                start=0.5,
                end=2.0,
                text=" Wait for the reveal",
                avg_logprob=-0.25,
                no_speech_prob=0.05,
                words=[SimpleNamespace(word="Wait", start=0.5, end=0.9, probability=0.95)],
            )
            info = SimpleNamespace(language="en", language_probability=0.98, duration=5.0)
            return iter([seg]), info

    monkeypatch.setattr("ml.audio_processing.transcriber.WhisperModel", FakeModel)
    monkeypatch.setattr("ml.audio_processing.transcriber.ctranslate2.get_cuda_device_count", lambda: 1)

    dm = DeviceManager(requested_device="cpu")
    # Force DeviceInfo to simulate CUDA selection while testing fallback
    object.__setattr__(
        dm,
        "info",
        type(dm.info)(
            device_type="cuda",
            device_name="Mock GPU",
            cuda_available=True,
            vram_total_gb=8.0,
            use_mixed_precision=True,
            recommended_batch_size=32,
        ),
    )

    tr = transcribe_audio(
        audio_wav_path=wav_path,
        device_manager=dm,
        model_size="tiny",
        has_audio=True,
    )
    assert calls == [("cuda", "int8_float16"), ("cpu", "int8")]
    assert tr.device_used == "cpu"
    assert tr.compute_type_used == "int8"
    assert len(tr.segments) == 1
    assert tr.segments[0].text == "Wait for the reveal"
    assert len(tr.segments[0].words) == 1


def test_audio_pipeline_live_faster_whisper_and_cache(tmp_path: Path) -> None:
    speech_wav = tmp_path / "speech.wav"
    if not _try_synthesize_speech_wav(speech_wav):
        _write_dynamic_test_wav(speech_wav)

    cfg = load_config()
    cfg.audio.whisper_model_size = "tiny"
    cfg.audio.chunk_duration_sec = 2.0

    dm = DeviceManager(requested_device="auto")
    art_dir = tmp_path / "artifacts"

    first = run_audio_processing(
        video_id="vid_phase3_test",
        artifact_dir=art_dir,
        audio_wav_path=speech_wav,
        has_audio=True,
        cfg=cfg,
        device_manager=dm,
    )
    assert first.cache_hit is False
    assert (art_dir / "audio_features.json").exists()
    assert (art_dir / "audio_features.npz").exists()
    assert (art_dir / "transcript.json").exists()
    assert len(first.acoustic_features.windows) > 0

    npz = np.load(art_dir / "audio_features.npz")
    assert npz["data"].shape == (len(first.acoustic_features.windows), 9)

    if speech_wav.stat().st_size > 10000 and len(first.transcript.segments) > 0:
        joined = " ".join(s.text.lower() for s in first.transcript.segments)
        assert any(tok in joined for tok in ("box", "mystery", "wait", "see"))

    second = run_audio_processing(
        video_id="vid_phase3_test",
        artifact_dir=art_dir,
        audio_wav_path=speech_wav,
        has_audio=True,
        cfg=cfg,
        device_manager=dm,
    )
    assert second.cache_hit is True
    assert second.transcript.segments == first.transcript.segments


def test_analyse_video_cli_with_audio(tmp_path: Path) -> None:
    ffmpeg_bin = find_executable("ffmpeg")
    assert ffmpeg_bin is not None

    speech_wav = tmp_path / "cli_speech.wav"
    if not _try_synthesize_speech_wav(speech_wav):
        _write_dynamic_test_wav(speech_wav)

    mp4_path = tmp_path / "cli_av.mp4"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=320x240:d=3:r=15",
        "-i",
        str(speech_wav),
        "-c:v",
        "mpeg4",
        "-c:a",
        "aac",
        "-shortest",
        str(mp4_path),
    ]
    proc_mux = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc_mux.returncode == 0, proc_mux.stderr

    # Write a lightweight YAML config using tiny Whisper model for fast CLI verification
    cfg_path = tmp_path / "test_cfg.yaml"
    cfg_path.write_text(
        f"""
paths:
  cache_dir: "{(tmp_path / 'cache').as_posix()}"
audio:
  whisper_model_size: "tiny"
  chunk_duration_sec: 2.0
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/analyse_video.py",
            "--input",
            str(mp4_path),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out_dir),
            "--skip-features",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert "audio_analysis" in summary
    assert (out_dir / "transcript.json").exists()
    assert (out_dir / "audio_features.json").exists()
