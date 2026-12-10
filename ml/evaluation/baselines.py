"""Conventional ad placement baselines for empirical comparison against AD.ADDER."""

from __future__ import annotations

from typing import Sequence

from ml.audio_processing.acoustic_features import AcousticFeaturesResult
from ml.video_processing.scenes import SceneSegment


def _apply_spacing(
    timestamps: Sequence[float],
    min_spacing_sec: float,
    max_recommendations: int,
) -> list[float]:
    selected: list[float] = []
    for ts in timestamps:
        if all(abs(ts - prev) >= min_spacing_sec for prev in selected):
            selected.append(round(float(ts), 3))
        if len(selected) >= max_recommendations:
            break
    return selected


def fixed_interval_baseline(
    duration_sec: float,
    interval_sec: float = 180.0,
    start_offset_sec: float = 60.0,
    max_recommendations: int = 8,
) -> list[float]:
    """Baseline 1: Place advertisements at uniform fixed time intervals."""
    if duration_sec <= 0.0 or interval_sec <= 0.0 or max_recommendations <= 0:
        return []
    t = start_offset_sec if start_offset_sec < duration_sec else 0.5 * duration_sec
    pts: list[float] = []
    while t < duration_sec and len(pts) < max_recommendations:
        pts.append(round(float(t), 3))
        t += interval_sec
    return pts


def scene_transition_baseline(
    scenes: Sequence[SceneSegment],
    min_spacing_sec: float = 180.0,
    max_recommendations: int = 8,
) -> list[float]:
    """Baseline 2: Place advertisements directly on PySceneDetect shot boundaries."""
    cut_times = [s.start_sec for s in scenes if s.start_sec > 0.0]
    return _apply_spacing(cut_times, min_spacing_sec, max_recommendations)


def audio_silence_baseline(
    acoustic: AcousticFeaturesResult | None,
    min_spacing_sec: float = 180.0,
    max_recommendations: int = 8,
) -> list[float]:
    """Baseline 3: Place advertisements at lowest-RMS acoustic valleys."""
    if acoustic is None or not acoustic.has_audio or not acoustic.windows:
        return []

    # Sort windows by ascending RMS energy (quietest intervals first)
    quiet_sorted = sorted(
        acoustic.windows,
        key=lambda w: w.rms_energy,
    )
    midpoints = [0.5 * (w.start_sec + w.end_sec) for w in quiet_sorted]
    return _apply_spacing(midpoints, min_spacing_sec, max_recommendations)

