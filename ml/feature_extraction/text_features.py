"""Transcript semantic embeddings and curiosity/risk cue scoring."""

from __future__ import annotations

import gc
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from ml.audio_processing.transcriber import TranscriptSegment
from ml.core.device import DeviceManager
from ml.core.exceptions import MediaProcessingError


ANTICIPATION_TEXT_ANCHORS: tuple[str, ...] = (
    "wait until you see what is inside this box right now",
    "about to open the package and reveal the surprise product",
    "getting ready to cut open the cake to see inside",
    "waiting for the experiment result and reaction",
    "countdown about to announce the winner of the challenge",
    "opening the mysterious door to see what is behind it",
)

RISK_TEXT_ANCHORS: tuple[str, ...] = (
    "important safety warning be very careful to avoid injury",
    "educational explanation step by step instructions to learn",
    "emotional personal confession serious loss or grief",
    "critical urgent instructions do not skip this part",
)

_CURIOSITY_PATTERN = re.compile(
    r"\b(wait|ready|inside|reveal|secret|mystery|surprise|about to|watch this|guess|winner|3\s*2\s*1|countdown|open(?:ing)?)\b",
    re.IGNORECASE,
)
_RISK_PATTERN = re.compile(
    r"\b(warning|danger|safety|careful|injury|hospital|emergency|died|loss|grief|cry|tutorial|remember this|do not|never)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TextSegmentSummary:
    """Time-aligned semantic and lexical anticipation/risk cues for a transcript segment."""

    segment_index: int
    start_sec: float
    end_sec: float
    text: str
    anticipation_sim: float
    risk_sim: float
    curiosity_keyword_hits: int
    risk_keyword_hits: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize text segment summary to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class TextFeatureResult:
    """Transcript embeddings and semantic cue summaries."""

    model_name: str
    device_used: str
    embedding_dim: int
    embeddings: np.ndarray
    segments: list[TextSegmentSummary]

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize text feature metadata and segment summaries."""
        return {
            "model_name": self.model_name,
            "device_used": self.device_used,
            "embedding_dim": self.embedding_dim,
            "segment_count": len(self.segments),
            "segments": [s.to_dict() for s in self.segments],
        }


def extract_transcript_features(
    segments: Sequence[TranscriptSegment],
    device_manager: DeviceManager,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    cache_dir: Path | None = None,
) -> TextFeatureResult:
    """Encode transcript segments into normalized embeddings and semantic cue scores."""
    if not segments:
        return TextFeatureResult(
            model_name=model_name,
            device_used=device_manager.info.device_type,
            embedding_dim=0,
            embeddings=np.empty((0, 0), dtype=np.float16),
            segments=[],
        )

    encoder: SentenceTransformer | None = None
    try:
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        encoder = SentenceTransformer(
            model_name_or_path=model_name,
            device=device_manager.info.device_type,
            cache_folder=str(cache_dir) if cache_dir else None,
        )
        texts = [s.text for s in segments]
        batch_size = max(1, device_manager.info.recommended_batch_size)

        seg_emb = encoder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        ant_emb = encoder.encode(
            list(ANTICIPATION_TEXT_ANCHORS),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        risk_emb = encoder.encode(
            list(RISK_TEXT_ANCHORS),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        ant_sims = np.max(seg_emb @ ant_emb.T, axis=1)
        risk_sims = np.max(seg_emb @ risk_emb.T, axis=1)

        summaries = [
            TextSegmentSummary(
                segment_index=seg.segment_index,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                text=seg.text,
                anticipation_sim=round(float(ant_sims[i]), 5),
                risk_sim=round(float(risk_sims[i]), 5),
                curiosity_keyword_hits=len(_CURIOSITY_PATTERN.findall(seg.text)),
                risk_keyword_hits=len(_RISK_PATTERN.findall(seg.text)),
            )
            for i, seg in enumerate(segments)
        ]

        return TextFeatureResult(
            model_name=model_name,
            device_used=device_manager.info.device_type,
            embedding_dim=int(seg_emb.shape[1]),
            embeddings=seg_emb.astype(np.float16),
            segments=summaries,
        )
    except Exception as exc:
        raise MediaProcessingError(f"Transcript text feature extraction failed: {exc}") from exc
    finally:
        if encoder is not None:
            del encoder
        gc.collect()
        device_manager.clear_cache()

