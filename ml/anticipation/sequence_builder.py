"""Temporal multimodal sequence construction for Event Anticipation (Model A)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ml.audio_processing.acoustic_features import AcousticFeaturesResult
from ml.event_detection.candidate_generator import CandidateWindow
from ml.feature_extraction.clip_extractor import ClipExtractionResult
from ml.feature_extraction.text_features import TextFeatureResult


CLIP_EMBED_DIM = 512
VISUAL_SCALAR_DIM = 5
ACOUSTIC_SCALAR_DIM = 5
TEXT_SCALAR_DIM = 4
TEMPORAL_POS_DIM = 1
TOTAL_SEQUENCE_DIM = (
    CLIP_EMBED_DIM
    + VISUAL_SCALAR_DIM
    + ACOUSTIC_SCALAR_DIM
    + TEXT_SCALAR_DIM
    + TEMPORAL_POS_DIM
)


@dataclass(frozen=True)
class CandidateSequence:
    """Fixed-length multimodal temporal sequence for a candidate interval."""

    candidate_id: int
    timestamps_sec: np.ndarray  # shape (T,)
    features: np.ndarray        # shape (T, TOTAL_SEQUENCE_DIM) float32
    valid_mask: np.ndarray      # shape (T,) bool

    @property
    def seq_len(self) -> int:
        return int(self.features.shape[0])


def _collect_visual_records(
    visual_sources: Sequence[ClipExtractionResult | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge dense and sparse visual features sorted by timestamp, deduplicating frames."""
    seen: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}
    for src in visual_sources:
        if src is None or not src.frame_summaries:
            continue
        has_emb = src.embeddings.ndim == 2 and src.embeddings.shape[0] == len(src.frame_summaries)
        for i, summary in enumerate(src.frame_summaries):
            if has_emb:
                emb = src.embeddings[i].astype(np.float32)
                if emb.shape[0] < CLIP_EMBED_DIM:
                    emb = np.pad(emb, (0, CLIP_EMBED_DIM - emb.shape[0]))
                elif emb.shape[0] > CLIP_EMBED_DIM:
                    emb = emb[:CLIP_EMBED_DIM]
            else:
                emb = np.zeros(CLIP_EMBED_DIM, dtype=np.float32)

            scalars = np.array(
                [
                    summary.anticipation_prompt_max,
                    summary.reveal_prompt_max,
                    summary.risk_prompt_max,
                    summary.visual_change_delta,
                    summary.top_prompt_score,
                ],
                dtype=np.float32,
            )
            # Prefer dense over sparse if same frame_index appears
            if summary.frame_index not in seen or summary.sampling_mode == "dense":
                seen[summary.frame_index] = (summary.timestamp_sec, emb, scalars)

    if not seen:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0, CLIP_EMBED_DIM), dtype=np.float32),
            np.empty((0, VISUAL_SCALAR_DIM), dtype=np.float32),
        )

    ordered = sorted(seen.values(), key=lambda item: item[0])
    ts = np.array([item[0] for item in ordered], dtype=np.float64)
    embs = np.stack([item[1] for item in ordered], axis=0)
    scas = np.stack([item[2] for item in ordered], axis=0)
    return ts, embs, scas


def build_candidate_sequence(
    candidate: CandidateWindow,
    visual_sources: Sequence[ClipExtractionResult | None],
    acoustic: AcousticFeaturesResult | None = None,
    text: TextFeatureResult | None = None,
    seq_len: int = 16,
) -> CandidateSequence:
    """Resample multimodal signals inside ``candidate`` into a ``(seq_len, D)`` sequence."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive.")

    w_start = candidate.window_start_sec
    w_end = max(w_start + 1e-3, candidate.window_end_sec)
    grid = np.linspace(w_start, w_end, num=seq_len, dtype=np.float64)

    v_ts, v_embs, v_scas = _collect_visual_records(visual_sources)
    seq = np.zeros((seq_len, TOTAL_SEQUENCE_DIM), dtype=np.float32)
    valid_mask = np.ones((seq_len,), dtype=bool)

    for step_idx, t in enumerate(grid):
        offset = 0

        # 1. Nearest CLIP visual embedding + scalar prompt cues
        if v_ts.size > 0:
            nearest_idx = int(np.argmin(np.abs(v_ts - t)))
            seq[step_idx, offset : offset + CLIP_EMBED_DIM] = v_embs[nearest_idx]
            offset += CLIP_EMBED_DIM
            seq[step_idx, offset : offset + VISUAL_SCALAR_DIM] = v_scas[nearest_idx]
        else:
            offset += CLIP_EMBED_DIM
        offset += VISUAL_SCALAR_DIM

        # 2. Acoustic window features overlapping or nearest to t
        if acoustic and acoustic.has_audio and acoustic.windows:
            ac_mids = np.array(
                [0.5 * (w.start_sec + w.end_sec) for w in acoustic.windows],
                dtype=np.float64,
            )
            ac_idx = int(np.argmin(np.abs(ac_mids - t)))
            aw = acoustic.windows[ac_idx]
            seq[step_idx, offset : offset + ACOUSTIC_SCALAR_DIM] = np.array(
                [
                    aw.rms_energy,
                    aw.rms_delta,
                    aw.onset_strength,
                    aw.spectral_flux,
                    aw.buildup_cue,
                ],
                dtype=np.float32,
            )
        offset += ACOUSTIC_SCALAR_DIM

        # 3. Transcript cues overlapping [t - 1.5s, t + 1.5s]
        if text and text.segments:
            matching = [
                seg for seg in text.segments if seg.end_sec >= (t - 1.5) and seg.start_sec <= (t + 1.5)
            ]
            if matching:
                ant_s = max(s.anticipation_sim for s in matching)
                rsk_s = max(s.risk_sim for s in matching)
                cur_h = min(1.0, sum(s.curiosity_keyword_hits for s in matching) / 3.0)
                rsk_h = min(1.0, sum(s.risk_keyword_hits for s in matching) / 3.0)
                seq[step_idx, offset : offset + TEXT_SCALAR_DIM] = np.array(
                    [ant_s, rsk_s, cur_h, rsk_h],
                    dtype=np.float32,
                )
        offset += TEXT_SCALAR_DIM

        # 4. Normalized relative position within candidate window
        rel_pos = (t - w_start) / max(1e-3, (w_end - w_start))
        seq[step_idx, offset] = float(np.clip(rel_pos, 0.0, 1.0))

    return CandidateSequence(
        candidate_id=candidate.candidate_id,
        timestamps_sec=grid,
        features=seq,
        valid_mask=valid_mask,
    )

