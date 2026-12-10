"""Batched OpenCLIP visual embedding and zero-shot semantic similarity extractor."""

from __future__ import annotations

import gc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import open_clip
import torch
from PIL import Image

from ml.core.device import DeviceManager
from ml.core.exceptions import MediaProcessingError
from ml.feature_extraction.visual_prompts import DEFAULT_VISUAL_PROMPTS, SemanticPrompt
from ml.video_processing.frames import SampledFrame


@dataclass(frozen=True)
class FrameVisualSummary:
    """Per-frame semantic prompt summary aligned to original video timestamps."""

    frame_index: int
    timestamp_sec: float
    sampling_mode: str
    top_prompt_id: str
    top_prompt_group: str
    top_prompt_score: float
    anticipation_prompt_max: float
    reveal_prompt_max: float
    risk_prompt_max: float
    visual_change_delta: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame summary to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ClipExtractionResult:
    """Outputs produced by batched OpenCLIP visual feature extraction."""

    model_name: str
    pretrained: str
    device_used: str
    embedding_dim: int
    prompt_ids: list[str]
    timestamps_sec: np.ndarray
    embeddings: np.ndarray
    prompt_similarities: np.ndarray
    frame_summaries: list[FrameVisualSummary]

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize metadata and per-frame summaries (arrays stored separately in NPZ)."""
        return {
            "model_name": self.model_name,
            "pretrained": self.pretrained,
            "device_used": self.device_used,
            "embedding_dim": self.embedding_dim,
            "prompt_ids": self.prompt_ids,
            "frame_count": len(self.frame_summaries),
            "frames": [f.to_dict() for f in self.frame_summaries],
        }


def _compute_summaries(
    frames: Sequence[SampledFrame],
    embeddings_f32: np.ndarray,
    similarities: np.ndarray,
    prompts: Sequence[SemanticPrompt],
) -> list[FrameVisualSummary]:
    anticipation_idx = [i for i, p in enumerate(prompts) if p.group == "anticipation"]
    reveal_idx = [i for i, p in enumerate(prompts) if p.group == "reveal"]
    risk_idx = [i for i, p in enumerate(prompts) if p.group == "risk_sensitive"]

    summaries: list[FrameVisualSummary] = []
    for i, frame in enumerate(frames):
        row = similarities[i]
        top_idx = int(np.argmax(row))
        top_prompt = prompts[top_idx]

        ant_max = float(np.max(row[anticipation_idx])) if anticipation_idx else 0.0
        rev_max = float(np.max(row[reveal_idx])) if reveal_idx else 0.0
        rsk_max = float(np.max(row[risk_idx])) if risk_idx else 0.0

        if i == 0:
            delta = 0.0
        else:
            sim_prev = float(np.dot(embeddings_f32[i], embeddings_f32[i - 1]))
            delta = max(0.0, 1.0 - sim_prev)

        summaries.append(
            FrameVisualSummary(
                frame_index=frame.frame_index,
                timestamp_sec=frame.timestamp_sec,
                sampling_mode=frame.sampling_mode,
                top_prompt_id=top_prompt.prompt_id,
                top_prompt_group=top_prompt.group,
                top_prompt_score=round(float(row[top_idx]), 5),
                anticipation_prompt_max=round(ant_max, 5),
                reveal_prompt_max=round(rev_max, 5),
                risk_prompt_max=round(rsk_max, 5),
                visual_change_delta=round(delta, 5),
            )
        )
    return summaries


def extract_clip_features(
    frames: Sequence[SampledFrame],
    device_manager: DeviceManager,
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
    prompts: Sequence[SemanticPrompt] = DEFAULT_VISUAL_PROMPTS,
    cache_dir: Path | None = None,
) -> ClipExtractionResult:
    """Extract batched L2-normalized CLIP embeddings and prompt similarities for frames."""
    if not frames:
        return ClipExtractionResult(
            model_name=model_name,
            pretrained=pretrained,
            device_used=device_manager.info.device_type,
            embedding_dim=0,
            prompt_ids=[p.prompt_id for p in prompts],
            timestamps_sec=np.empty((0,), dtype=np.float64),
            embeddings=np.empty((0, 0), dtype=np.float16),
            prompt_similarities=np.empty((0, len(prompts)), dtype=np.float32),
            frame_summaries=[],
        )

    model = None
    try:
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name=model_name,
            pretrained=pretrained,
            device=device_manager.torch_device,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
        tokenizer = open_clip.get_tokenizer(
            model_name=model_name,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
        model.eval()

        with torch.no_grad(), device_manager.autocast_context():
            text_tokens = tokenizer([p.text for p in prompts]).to(device_manager.torch_device)
            text_feats = model.encode_text(text_tokens)
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
            text_feats_np = text_feats.float().cpu().numpy()

        batch_size = max(1, device_manager.info.recommended_batch_size)
        embed_batches: list[np.ndarray] = []

        for start in range(0, len(frames), batch_size):
            batch_frames = frames[start : start + batch_size]
            tensors = []
            for f in batch_frames:
                frame_path = Path(f.path)
                if not frame_path.exists():
                    raise MediaProcessingError(f"Sampled frame not found: {frame_path}")
                with Image.open(frame_path) as img:
                    tensors.append(preprocess(img.convert("RGB")))
            batch_tensor = torch.stack(tensors).to(device_manager.torch_device)

            with torch.no_grad(), device_manager.autocast_context():
                img_feats = model.encode_image(batch_tensor)
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
                embed_batches.append(img_feats.float().cpu().numpy())

        embeddings_f32 = np.concatenate(embed_batches, axis=0).astype(np.float32)
        similarities = (embeddings_f32 @ text_feats_np.T).astype(np.float32)
        timestamps = np.array([f.timestamp_sec for f in frames], dtype=np.float64)
        summaries = _compute_summaries(frames, embeddings_f32, similarities, prompts)

        return ClipExtractionResult(
            model_name=model_name,
            pretrained=pretrained,
            device_used=device_manager.info.device_type,
            embedding_dim=int(embeddings_f32.shape[1]),
            prompt_ids=[p.prompt_id for p in prompts],
            timestamps_sec=timestamps,
            embeddings=embeddings_f32.astype(np.float16),
            prompt_similarities=similarities,
            frame_summaries=summaries,
        )
    except MediaProcessingError:
        raise
    except Exception as exc:
        raise MediaProcessingError(f"CLIP feature extraction failed: {exc}") from exc
    finally:
        if model is not None:
            del model
        gc.collect()
        device_manager.clear_cache()

