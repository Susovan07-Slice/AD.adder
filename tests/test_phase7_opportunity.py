"""Phase 7 tests for Model B tabular features, XGBoost baseline, and neural ranker."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.ad_scoring import (
    OPPORTUNITY_FEATURE_NAMES,
    AdOpportunityNet,
    OpportunityXGBBaseline,
    extract_opportunity_features,
    load_opportunity_checkpoint,
    predict_ad_opportunity,
    save_opportunity_checkpoint,
)
from ml.anticipation.predictor import AnticipationPrediction
from ml.audio_processing.acoustic_features import AcousticFeaturesResult, AcousticWindow
from ml.core.device import DeviceManager
from ml.event_detection.candidate_generator import CandidateWindow
from ml.feature_extraction.clip_extractor import ClipExtractionResult, FrameVisualSummary
from ml.feature_extraction.text_features import TextFeatureResult, TextSegmentSummary
from ml.video_processing.scenes import SceneSegment


def _make_phase7_inputs() -> tuple[
    list[CandidateWindow],
    list[AnticipationPrediction],
    ClipExtractionResult,
    AcousticFeaturesResult,
    TextFeatureResult,
    list[SceneSegment],
]:
    cands = [
        CandidateWindow(
            candidate_id=0,
            peak_timestamp_sec=20.0,
            window_start_sec=10.0,
            window_end_sec=28.0,
            heuristic_score=0.82,
            score_source="stage2_heuristic",
            dominant_cues=["transcript_curiosity", "visual_anticipation"],
            signal_breakdown={"visual_anticipation": 0.8, "audio_buildup": 0.7, "text_anticipation": 0.85, "text_risk": 0.05},
            transcript_excerpt="Wait until you see what is inside this sealed mystery box!",
        ),
        CandidateWindow(
            candidate_id=1,
            peak_timestamp_sec=50.0,
            window_start_sec=42.0,
            window_end_sec=58.0,
            heuristic_score=0.14,
            score_source="stage2_heuristic",
            dominant_cues=["baseline_multimodal"],
            signal_breakdown={"visual_anticipation": 0.1, "audio_buildup": 0.05, "text_anticipation": 0.05, "text_risk": 0.75},
            transcript_excerpt="Warning always wear protective gloves.",
        ),
    ]
    ants = [
        AnticipationPrediction(
            candidate_id=0,
            predicted_event="unboxing_reveal",
            event_probability=0.86,
            estimated_reveal_sec=25.0,
            anticipation_score=0.84,
            class_probabilities={"unboxing_reveal": 0.86},
            model_source="baseline_heuristic",
        ),
        AnticipationPrediction(
            candidate_id=1,
            predicted_event="no_upcoming_event",
            event_probability=0.20,
            estimated_reveal_sec=50.2,
            anticipation_score=0.14,
            class_probabilities={"no_upcoming_event": 0.80},
            model_source="baseline_heuristic",
        ),
    ]
    vis = ClipExtractionResult(
        model_name="ViT-B-32",
        pretrained="mock",
        device_used="cpu",
        embedding_dim=512,
        prompt_ids=[],
        timestamps_sec=np.array([12.0, 15.0, 19.0, 22.0, 26.0]),
        embeddings=np.zeros((5, 512), dtype=np.float16),
        prompt_similarities=np.zeros((5, 0), dtype=np.float32),
        frame_summaries=[
            FrameVisualSummary(360, 12.0, "dense", "unboxing_opening", "anticipation", 0.35, 0.35, 0.05, 0.02, 0.05),
            FrameVisualSummary(450, 15.0, "dense", "unboxing_opening", "anticipation", 0.55, 0.55, 0.05, 0.02, 0.12),
            FrameVisualSummary(570, 19.0, "dense", "hidden_object", "anticipation", 0.85, 0.85, 0.10, 0.02, 0.22),
            FrameVisualSummary(660, 22.0, "dense", "hidden_object", "anticipation", 0.90, 0.90, 0.15, 0.02, 0.25),
            FrameVisualSummary(780, 26.0, "dense", "product_reveal", "reveal", 0.92, 0.15, 0.92, 0.02, 0.40),
        ],
    )
    acoustic = AcousticFeaturesResult(
        has_audio=True,
        sample_rate=16000,
        duration_sec=80.0,
        hop_duration_sec=1.0,
        chunk_duration_sec=30.0,
        windows=[
            AcousticWindow(float(t), float(t + 1), 0.1 + 0.02 * (t - 10), 0.04, 0.3, 1200.0, 0.2, 0.05, min(0.95, 0.2 + 0.05 * (t - 10)))
            for t in range(10, 26)
        ],
    )
    text = TextFeatureResult(
        model_name="mock",
        device_used="cpu",
        embedding_dim=384,
        embeddings=np.empty((0, 384), dtype=np.float16),
        segments=[
            TextSegmentSummary(0, 17.0, 21.0, cands[0].transcript_excerpt, 0.85, 0.04, 3, 0),
            TextSegmentSummary(1, 47.0, 52.0, cands[1].transcript_excerpt, 0.05, 0.82, 0, 2),
        ],
    )
    scenes = [
        SceneSegment(0, 0.0, 14.0, 14.0, 0, 420),
        SceneSegment(1, 14.0, 32.0, 18.0, 420, 960),
        SceneSegment(2, 32.0, 80.0, 48.0, 960, 2400),
    ]
    return cands, ants, vis, acoustic, text, scenes


def test_opportunity_feature_extraction() -> None:
    cands, ants, vis, acoustic, text, scenes = _make_phase7_inputs()
    feats = extract_opportunity_features(
        candidates=cands,
        anticipation_preds=ants,
        video_duration_sec=80.0,
        visual_sources=[vis],
        acoustic=acoustic,
        text=text,
        scenes=scenes,
    )
    assert len(feats) == 2
    assert feats[0].vector.shape == (len(OPPORTUNITY_FEATURE_NAMES),)
    assert feats[0].feature_map["reveal_proximity_sec"] == pytest.approx(5.0)
    assert feats[0].feature_map["visual_anticipation_slope"] > 0.0
    assert feats[0].feature_map["audio_buildup_slope"] > 0.0
    assert feats[0].feature_map["time_since_last_scene_cut_sec"] == pytest.approx(6.0)
    assert feats[0].feature_map["time_to_next_scene_cut_sec"] == pytest.approx(12.0)


def test_xgb_baseline_fit_save_load_and_guards(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_feat = len(OPPORTUNITY_FEATURE_NAMES)
    pos = rng.normal(loc=0.8, scale=0.1, size=(20, n_feat)).astype(np.float32)
    neg = rng.normal(loc=0.1, scale=0.1, size=(20, n_feat)).astype(np.float32)
    x = np.vstack([pos, neg])
    y = np.array([1] * 20 + [0] * 20)

    xgb = OpportunityXGBBaseline(n_estimators=25, max_depth=3)
    with pytest.raises(RuntimeError):
        xgb.predict_proba(x[:2])
    with pytest.raises(ValueError):
        xgb.save(tmp_path / "untrained.ubj")

    xgb.fit(x, y, dataset_version="synthetic_test")
    probs_before = xgb.predict_proba(x)
    assert float(np.mean(probs_before[:20])) > float(np.mean(probs_before[20:]))

    model_path = tmp_path / "xgb_opp.ubj"
    xgb.save(model_path)
    reloaded = OpportunityXGBBaseline.load(model_path)
    probs_after = reloaded.predict_proba(x)
    assert np.allclose(probs_before, probs_after, atol=1e-5)

    # Guard against tampered metadata claiming 0 trained samples
    meta_path = model_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["trained_samples"] = 0
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        OpportunityXGBBaseline.load(model_path)


def test_neural_opportunity_net_training_and_predictor_modes(tmp_path: Path) -> None:
    cands, ants, vis, acoustic, text, scenes = _make_phase7_inputs()
    feats = extract_opportunity_features(cands, ants, 80.0, [vis], acoustic, text, scenes)
    dm = DeviceManager(requested_device="auto")

    # 1. Rule baseline mode
    rule_preds = predict_ad_opportunity(cands, ants, feats, dm)
    assert [p.model_source for p in rule_preds] == ["rule_baseline", "rule_baseline"]
    assert rule_preds[0].opportunity_probability > rule_preds[1].opportunity_probability
    assert rule_preds[0].opportunity_category == "prime_pre_reveal"
    assert rule_preds[0].recommended_timestamp_sec <= ants[0].estimated_reveal_sec
    assert rule_preds[0].recommended_insertion_window[1] <= ants[0].estimated_reveal_sec

    # 2. Trained XGBoost mode
    rng = np.random.default_rng(7)
    n_feat = len(OPPORTUNITY_FEATURE_NAMES)
    x_train = np.vstack([
        rng.normal(0.85, 0.1, (16, n_feat)),
        rng.normal(0.10, 0.1, (16, n_feat)),
    ]).astype(np.float32)
    y_train = np.array([1] * 16 + [0] * 16)
    xgb_path = OpportunityXGBBaseline(n_estimators=20).fit(x_train, y_train).save(tmp_path / "xgb.ubj")

    xgb_preds = predict_ad_opportunity(cands, ants, feats, dm, xgb_model_path=xgb_path)
    assert all(p.model_source == "trained_xgboost" for p in xgb_preds)
    assert all(p.recommended_timestamp_sec <= a.estimated_reveal_sec for p, a in zip(xgb_preds, ants))

    # 3. Trained Neural mode with calibration temperature & checkpoint guard
    net = AdOpportunityNet().to(dm.torch_device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    tx = torch.from_numpy(x_train).to(dm.torch_device)
    ty = torch.from_numpy(y_train.astype(np.float32)).to(dm.torch_device)
    net.train()
    for _ in range(5):
        logits = net(tx)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits / net.temperature, ty)
        opt.zero_grad()
        loss.backward()
        opt.step()

    nn_ckpt = save_opportunity_checkpoint(
        tmp_path / "opp_net.pt",
        net,
        trained_epochs=5,
        feature_mean=x_train.mean(axis=0).tolist(),
        feature_std=x_train.std(axis=0).tolist(),
    )
    loaded_net, _ = load_opportunity_checkpoint(nn_ckpt, dm.torch_device)
    assert float(loaded_net.temperature.item()) > 0.0

    nn_preds = predict_ad_opportunity(cands, ants, feats, dm, neural_checkpoint_path=nn_ckpt)
    assert all(p.model_source == "trained_neural_opportunity" for p in nn_preds)
    assert all(0.0 <= p.opportunity_probability <= 1.0 for p in nn_preds)
    assert all(p.recommended_timestamp_sec <= a.estimated_reveal_sec for p, a in zip(nn_preds, ants))

