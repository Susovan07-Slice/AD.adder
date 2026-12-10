"""Stage 2 multimodal signal alignment and heuristic candidate scoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from ml.audio_processing.acoustic_features import AcousticFeaturesResult
from ml.feature_extraction.clip_extractor import ClipExtractionResult
from ml.feature_extraction.text_features import TextFeatureResult
from ml.video_processing.scenes import SceneSegment


@dataclass(frozen=True)
class TimelinePoint:
    """Aligned multimodal signals at a single timestamp on the Stage 2 grid."""

    timestamp_sec: float
    visual_anticipation: float
    visual_reveal: float
    visual_risk: float
    visual_change: float
    scene_proximity: float
    audio_buildup: float
    audio_rms: float
    text_anticipation: float
    text_risk: float
    curiosity_hits: int
    risk_hits: int
    heuristic_candidate_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize timeline point to a JSON-compatible dictionary."""
        return asdict(self)


def _min_max_norm(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if vmax - vmin <= 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - vmin) / (vmax - vmin)).astype(np.float32)


def build_multimodal_timeline(
    duration_sec: float,
    visual: ClipExtractionResult,
    scenes: Sequence[SceneSegment],
    acoustic: AcousticFeaturesResult | None = None,
    text: TextFeatureResult | None = None,
    grid_step_sec: float = 1.0,
) -> list[TimelinePoint]:
    """Align Stage 1 sparse visual, scene, acoustic, and transcript signals.

    Produces a uniform timeline anchored to the original video timeline and
    computes an explicit ``heuristic_candidate_score`` (Stage 2 heuristic,
    distinct from trained ML models introduced in Phases 6-8).
    """
    if duration_sec <= 0.0:
        return []
    if grid_step_sec <= 0.0:
        raise ValueError("grid_step_sec must be positive.")

    grid = np.arange(0.0, duration_sec, grid_step_sec, dtype=np.float64)
    if grid.size == 0:
        grid = np.array([0.0], dtype=np.float64)

    n = grid.size
    vis_ant = np.zeros(n, dtype=np.float32)
    vis_rev = np.zeros(n, dtype=np.float32)
    vis_rsk = np.zeros(n, dtype=np.float32)
    vis_chg = np.zeros(n, dtype=np.float32)

    if visual.frame_summaries:
        v_ts = np.array([f.timestamp_sec for f in visual.frame_summaries], dtype=np.float64)
        order = np.argsort(v_ts)
        v_ts = v_ts[order]
        vis_ant = np.interp(
            grid, v_ts, np.array([visual.frame_summaries[i].anticipation_prompt_max for i in order])
        ).astype(np.float32)
        vis_rev = np.interp(
            grid, v_ts, np.array([visual.frame_summaries[i].reveal_prompt_max for i in order])
        ).astype(np.float32)
        vis_rsk = np.interp(
            grid, v_ts, np.array([visual.frame_summaries[i].risk_prompt_max for i in order])
        ).astype(np.float32)
        vis_chg = np.interp(
            grid, v_ts, np.array([visual.frame_summaries[i].visual_change_delta for i in order])
        ).astype(np.float32)

    vis_ant_n = _min_max_norm(vis_ant) if np.max(vis_ant) > np.min(vis_ant) else np.clip(vis_ant, 0.0, 1.0)
    vis_chg_n = np.clip(vis_chg * 2.0, 0.0, 1.0)

    # Scene cut proximity (Gaussian kernel sigma=2.0s; supporting cue only)
    scene_prox = np.zeros(n, dtype=np.float32)
    cut_times = [s.start_sec for s in scenes if s.start_sec > 0.0]
    if cut_times:
        cuts_arr = np.array(cut_times, dtype=np.float64)
        dists = np.min(np.abs(grid[:, None] - cuts_arr[None, :]), axis=1)
        scene_prox = np.exp(-0.5 * (dists / 2.0) ** 2).astype(np.float32)

    # Acoustic buildup and RMS
    has_audio = bool(acoustic and acoustic.has_audio and acoustic.windows)
    aud_buildup = np.zeros(n, dtype=np.float32)
    aud_rms = np.zeros(n, dtype=np.float32)
    if has_audio and acoustic is not None:
        a_mid = np.array(
            [0.5 * (w.start_sec + w.end_sec) for w in acoustic.windows],
            dtype=np.float64,
        )
        a_order = np.argsort(a_mid)
        a_mid = a_mid[a_order]
        aud_buildup = np.interp(
            grid, a_mid, np.array([acoustic.windows[i].buildup_cue for i in a_order])
        ).astype(np.float32)
        raw_rms = np.interp(
            grid, a_mid, np.array([acoustic.windows[i].rms_energy for i in a_order])
        ).astype(np.float32)
        aud_rms = _min_max_norm(raw_rms)

    # Transcript semantic & lexical cues
    has_text = bool(text and text.segments)
    txt_ant = np.zeros(n, dtype=np.float32)
    txt_rsk = np.zeros(n, dtype=np.float32)
    cur_hits = np.zeros(n, dtype=np.int32)
    rsk_hits = np.zeros(n, dtype=np.int32)

    if has_text and text is not None:
        for i, t in enumerate(grid):
            # Include segments overlapping [t - 1.5s, t + 1.5s]
            matching = [
                seg for seg in text.segments if seg.end_sec >= (t - 1.5) and seg.start_sec <= (t + 1.5)
            ]
            if matching:
                best_ant = max(s.anticipation_sim for s in matching)
                best_rsk = max(s.risk_sim for s in matching)
                c_hit = sum(s.curiosity_keyword_hits for s in matching)
                r_hit = sum(s.risk_keyword_hits for s in matching)
                txt_ant[i] = min(1.0, max(0.0, best_ant) + 0.18 * c_hit)
                txt_rsk[i] = min(1.0, max(0.0, best_rsk) + 0.22 * r_hit)
                cur_hits[i] = c_hit
                rsk_hits[i] = r_hit

    # Dynamic modality weighting so silent or speech-free videos still score meaningfully
    if has_text and has_audio:
        raw_score = (
            0.35 * txt_ant
            + 0.30 * vis_ant_n
            + 0.20 * aud_buildup
            + 0.10 * vis_chg_n
            + 0.05 * scene_prox
        )
    elif has_audio:
        raw_score = (
            0.45 * vis_ant_n
            + 0.30 * aud_buildup
            + 0.15 * vis_chg_n
            + 0.10 * scene_prox
        )
    else:
        raw_score = 0.60 * vis_ant_n + 0.25 * vis_chg_n + 0.15 * scene_prox

    # Down-weight overt risk cues; never treat pure risk/safety or post-reveal as high opportunity
    risk_penalty = 0.35 * np.maximum(txt_rsk, np.clip(vis_rsk, 0.0, 1.0))
    reveal_discount = 0.15 * np.clip(vis_rev - vis_ant, 0.0, 1.0)
    heuristic_score = np.clip(raw_score - risk_penalty - reveal_discount, 0.0, 1.0)

    points: list[TimelinePoint] = []
    for i, t in enumerate(grid):
        points.append(
            TimelinePoint(
                timestamp_sec=round(float(t), 3),
                visual_anticipation=round(float(vis_ant[i]), 5),
                visual_reveal=round(float(vis_rev[i]), 5),
                visual_risk=round(float(vis_rsk[i]), 5),
                visual_change=round(float(vis_chg[i]), 5),
                scene_proximity=round(float(scene_prox[i]), 5),
                audio_buildup=round(float(aud_buildup[i]), 5),
                audio_rms=round(float(aud_rms[i]), 5),
                text_anticipation=round(float(txt_ant[i]), 5),
                text_risk=round(float(txt_rsk[i]), 5),
                curiosity_hits=int(cur_hits[i]),
                risk_hits=int(rsk_hits[i]),
                heuristic_candidate_score=round(float(heuristic_score[i]), 5),
            )
        )
    return points

