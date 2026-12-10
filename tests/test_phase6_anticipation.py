"""Phase 6 tests for Model A temporal sequence construction, Transformer, and predictor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ml.anticipation import (
    EVENT_CATEGORIES,
    TOTAL_SEQUENCE_DIM,
    AnticipationModelConfig,
    EventAnticipationTransformer,
    build_candidate_sequence,
    load_anticipation_checkpoint,
    predict_event_anticipation,
    save_anticipation_checkpoint,
)
from ml.audio_processing.acoustic_features import AcousticFeaturesResult, AcousticWindow
from ml.core.device import DeviceManager
from ml.event_detection.candidate_generator import CandidateWindow
from ml.feature_extraction.clip_extractor import ClipExtractionResult, FrameVisualSummary
from ml.feature_extraction.text_features import TextFeatureResult, TextSegmentSummary


def _make_candidate_and_signals() -> tuple[
    CandidateWindow,
    ClipExtractionResult,
    ClipExtractionResult,
    AcousticFeaturesResult,
    TextFeatureResult,
]:
    cand = CandidateWindow(
        candidate_id=0,
        peak_timestamp_sec=20.0,
        window_start_sec=10.0,
        window_end_sec=28.0,
        heuristic_score=0.78,
        score_source="stage2_heuristic",
        dominant_cues=["transcript_curiosity", "visual_anticipation"],
        signal_breakdown={"visual_anticipation": 0.8},
        transcript_excerpt="Wait until you see what is inside this mystery box!",
    )

    sparse = ClipExtractionResult(
        model_name="ViT-B-32",
        pretrained="mock",
        device_used="cpu",
        embedding_dim=512,
        prompt_ids=[],
        timestamps_sec=np.array([12.0, 24.0]),
        embeddings=np.ones((2, 512), dtype=np.float16) * 0.05,
        prompt_similarities=np.zeros((2, 0), dtype=np.float32),
        frame_summaries=[
            FrameVisualSummary(360, 12.0, "sparse", "unboxing_opening", "anticipation", 0.5, 0.5, 0.1, 0.05, 0.1),
            FrameVisualSummary(720, 24.0, "sparse", "product_reveal", "reveal", 0.7, 0.2, 0.7, 0.05, 0.3),
        ],
    )
    dense = ClipExtractionResult(
        model_name="ViT-B-32",
        pretrained="mock",
        device_used="cpu",
        embedding_dim=512,
        prompt_ids=[],
        timestamps_sec=np.array([19.0, 25.0]),
        embeddings=np.ones((2, 512), dtype=np.float16) * 0.10,
        prompt_similarities=np.zeros((2, 0), dtype=np.float32),
        frame_summaries=[
            FrameVisualSummary(570, 19.0, "dense", "hidden_object", "anticipation", 0.85, 0.85, 0.1, 0.05, 0.2),
            FrameVisualSummary(750, 25.0, "dense", "product_reveal", "reveal", 0.88, 0.15, 0.88, 0.05, 0.4),
        ],
    )
    acoustic = AcousticFeaturesResult(
        has_audio=True,
        sample_rate=16000,
        duration_sec=40.0,
        hop_duration_sec=1.0,
        chunk_duration_sec=30.0,
        windows=[
            AcousticWindow(float(t), float(t + 1), 0.2, 0.05, 0.3, 1000.0, 0.15, 0.04, 0.6)
            for t in range(10, 30)
        ],
    )
    text = TextFeatureResult(
        model_name="mock",
        device_used="cpu",
        embedding_dim=384,
        embeddings=np.empty((0, 384), dtype=np.float16),
        segments=[
            TextSegmentSummary(0, 17.0, 21.5, cand.transcript_excerpt, 0.82, 0.05, 3, 0)
        ],
    )
    return cand, sparse, dense, acoustic, text


def test_sequence_builder_shapes_and_alignment() -> None:
    cand, sparse, dense, acoustic, text = _make_candidate_and_signals()
    seq = build_candidate_sequence(
        candidate=cand,
        visual_sources=[sparse, dense],
        acoustic=acoustic,
        text=text,
        seq_len=16,
    )
    assert seq.features.shape == (16, TOTAL_SEQUENCE_DIM)
    assert seq.features.dtype == np.float32
    assert seq.timestamps_sec[0] == pytest.approx(10.0)
    assert seq.timestamps_sec[-1] == pytest.approx(28.0)
    # Last feature column is normalized temporal position in [0, 1]
    assert seq.features[0, -1] == pytest.approx(0.0)
    assert seq.features[-1, -1] == pytest.approx(1.0)


def test_transformer_forward_backward_and_checkpoint_guards(tmp_path: Path) -> None:
    dm = DeviceManager(requested_device="auto")
    cfg = AnticipationModelConfig(d_model=64, nhead=4, num_layers=1, dim_feedforward=128)
    model = EventAnticipationTransformer(cfg).to(dm.torch_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    x = torch.randn(4, 16, TOTAL_SEQUENCE_DIM, device=dm.torch_device)
    mask = torch.ones(4, 16, dtype=torch.bool, device=dm.torch_device)
    target_cls = torch.tensor([0, 1, 2, 3], dtype=torch.long, device=dm.torch_device)

    model.train()
    with dm.autocast_context():
        out = model(x, valid_mask=mask)
        loss = torch.nn.functional.cross_entropy(out["event_logits"], target_cls)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert out["event_logits"].shape == (4, len(EVENT_CATEGORIES))
    assert out["anticipation_score"].shape == (4,)
    assert torch.all((out["anticipation_score"] >= 0.0) & (out["anticipation_score"] <= 1.0))

    ckpt_path = tmp_path / "anticipation.pt"
    with pytest.raises(ValueError):
        save_anticipation_checkpoint(ckpt_path, model, trained_epochs=0)

    save_anticipation_checkpoint(ckpt_path, model, trained_epochs=3, metrics={"loss": 0.42})
    reloaded, meta = load_anticipation_checkpoint(ckpt_path, dm.torch_device)
    assert meta["trained_epochs"] == 3
    reloaded.eval()
    with torch.no_grad():
        out2 = reloaded(x[:1], valid_mask=mask[:1])
    assert out2["event_logits"].shape == (1, len(EVENT_CATEGORIES))


def test_predictor_baseline_vs_trained_checkpoint(tmp_path: Path) -> None:
    cand, sparse, dense, acoustic, text = _make_candidate_and_signals()
    seq = build_candidate_sequence(cand, [sparse, dense], acoustic, text, seq_len=16)
    dm = DeviceManager(requested_device="cpu")

    # Without checkpoint -> explicitly labeled baseline_heuristic
    base_preds = predict_event_anticipation(
        candidates=[cand],
        sequences=[seq],
        video_duration_sec=60.0,
        device_manager=dm,
        checkpoint_path=None,
        visual_sources=[dense, sparse],
    )
    assert len(base_preds) == 1
    assert base_preds[0].model_source == "baseline_heuristic"
    assert base_preds[0].predicted_event == "unboxing_reveal"
    assert base_preds[0].estimated_reveal_sec == pytest.approx(25.0, abs=0.1)

    # With trained checkpoint -> trained_transformer
    model = EventAnticipationTransformer()
    ckpt_path = save_anticipation_checkpoint(tmp_path / "model_a.pt", model, trained_epochs=2)
    nn_preds = predict_event_anticipation(
        candidates=[cand],
        sequences=[seq],
        video_duration_sec=60.0,
        device_manager=dm,
        checkpoint_path=ckpt_path,
    )
    assert len(nn_preds) == 1
    assert nn_preds[0].model_source == "trained_transformer"
    assert nn_preds[0].predicted_event in EVENT_CATEGORIES
    assert 0.0 <= nn_preds[0].anticipation_score <= 1.0
    assert nn_preds[0].estimated_reveal_sec >= cand.peak_timestamp_sec

