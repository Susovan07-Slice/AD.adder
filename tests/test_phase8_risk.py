"""Phase 8 tests for Model C interruption risk features, classifier, and rejection gating."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.ad_scoring.predictor import AdOpportunityPrediction
from ml.anticipation.predictor import AnticipationPrediction
from ml.audio_processing.transcriber import TranscriptSegment, TranscriptWord
from ml.event_detection.candidate_generator import CandidateWindow
from ml.feature_extraction.clip_extractor import ClipExtractionResult, FrameVisualSummary
from ml.feature_extraction.text_features import TextFeatureResult, TextSegmentSummary
from ml.feature_extraction.visual_prompts import DEFAULT_VISUAL_PROMPTS
from ml.interruption_risk import (
    RISK_FEATURE_NAMES,
    RiskClassifierBaseline,
    extract_risk_features,
    predict_interruption_risk,
)


def _prompt_sim_row(target_id: str, value: float) -> np.ndarray:
    row = np.full(len(DEFAULT_VISUAL_PROMPTS), 0.05, dtype=np.float32)
    for idx, p in enumerate(DEFAULT_VISUAL_PROMPTS):
        if p.prompt_id == target_id:
            row[idx] = value
    return row


def test_high_suspense_safety_and_emotional_moments_are_rejected() -> None:
    cands = [
        # Candidate 0: High anticipation BUT safety-critical warning
        CandidateWindow(
            candidate_id=0,
            peak_timestamp_sec=15.0,
            window_start_sec=8.0,
            window_end_sec=22.0,
            heuristic_score=0.85,
            score_source="stage2_heuristic",
            dominant_cues=["visual_anticipation"],
            signal_breakdown={"text_risk": 0.85, "visual_risk": 0.82},
            transcript_excerpt="Warning do not touch high voltage without protective gear.",
        ),
        # Candidate 1: High anticipation AND safe pre-reveal unboxing pause
        CandidateWindow(
            candidate_id=1,
            peak_timestamp_sec=45.0,
            window_start_sec=38.0,
            window_end_sec=52.0,
            heuristic_score=0.86,
            score_source="stage2_heuristic",
            dominant_cues=["transcript_curiosity", "visual_anticipation"],
            signal_breakdown={"text_risk": 0.03, "visual_risk": 0.04},
            transcript_excerpt="Let us open this package.",
        ),
        # Candidate 2: Emotional sensitive moment
        CandidateWindow(
            candidate_id=2,
            peak_timestamp_sec=75.0,
            window_start_sec=68.0,
            window_end_sec=82.0,
            heuristic_score=0.70,
            score_source="stage2_heuristic",
            dominant_cues=["visual_anticipation"],
            signal_breakdown={"text_risk": 0.80, "visual_risk": 0.80},
            transcript_excerpt="After my father passed away I was heartbroken.",
        ),
    ]
    ants = [
        AnticipationPrediction(0, "experiment_result", 0.90, 18.0, 0.90, {}, "baseline_heuristic"),
        AnticipationPrediction(1, "unboxing_reveal", 0.88, 48.0, 0.86, {}, "baseline_heuristic"),
        AnticipationPrediction(2, "mystery_reveal", 0.75, 78.0, 0.75, {}, "baseline_heuristic"),
    ]
    opps = [
        AdOpportunityPrediction(0, 0.80, "prime_pre_reveal", 15.0, (12.0, 17.0), 3.0, "rule_baseline"),
        AdOpportunityPrediction(1, 0.84, "prime_pre_reveal", 45.0, (42.0, 47.0), 3.0, "rule_baseline"),
        AdOpportunityPrediction(2, 0.68, "prime_pre_reveal", 75.0, (72.0, 77.0), 3.0, "rule_baseline"),
    ]

    prompt_ids = [p.prompt_id for p in DEFAULT_VISUAL_PROMPTS]
    sims = np.vstack(
        [
            _prompt_sim_row("safety_warning", 0.88),
            _prompt_sim_row("unboxing_opening", 0.85),
            _prompt_sim_row("emotional_moment", 0.86),
        ]
    )
    vis = ClipExtractionResult(
        model_name="ViT-B-32",
        pretrained="mock",
        device_used="cpu",
        embedding_dim=512,
        prompt_ids=prompt_ids,
        timestamps_sec=np.array([15.0, 45.0, 75.0]),
        embeddings=np.zeros((3, 512), dtype=np.float16),
        prompt_similarities=sims,
        frame_summaries=[
            FrameVisualSummary(450, 15.0, "dense", "safety_warning", "risk_sensitive", 0.88, 0.4, 0.1, 0.88, 0.1),
            FrameVisualSummary(1350, 45.0, "dense", "unboxing_opening", "anticipation", 0.85, 0.85, 0.1, 0.04, 0.1),
            FrameVisualSummary(2250, 75.0, "dense", "emotional_moment", "risk_sensitive", 0.86, 0.3, 0.1, 0.86, 0.1),
        ],
    )
    text = TextFeatureResult(
        model_name="mock",
        device_used="cpu",
        embedding_dim=384,
        embeddings=np.empty((0, 384), dtype=np.float16),
        segments=[
            TextSegmentSummary(0, 13.0, 17.0, cands[0].transcript_excerpt, 0.1, 0.85, 0, 2),
            TextSegmentSummary(1, 40.0, 43.0, cands[1].transcript_excerpt, 0.8, 0.03, 1, 0),
            TextSegmentSummary(2, 73.0, 77.0, cands[2].transcript_excerpt, 0.1, 0.82, 0, 2),
        ],
    )
    tr_segs = [
        TranscriptSegment(0, 13.0, 17.0, cands[0].transcript_excerpt, -0.2, 0.01, []),
        # Candidate 1 insertion at 45.0s occurs during a clean pause after segment ends at 43.0s
        TranscriptSegment(1, 40.0, 43.0, cands[1].transcript_excerpt, -0.2, 0.01, []),
        TranscriptSegment(2, 73.0, 77.0, cands[2].transcript_excerpt, -0.2, 0.01, []),
    ]

    r_feats = extract_risk_features(
        candidates=cands,
        anticipation_preds=ants,
        opportunity_preds=opps,
        visual_sources=[vis],
        text=text,
        transcript_segments=tr_segs,
    )
    assert len(r_feats) == 3
    assert r_feats[0].vector.shape == (len(RISK_FEATURE_NAMES),)

    preds = predict_interruption_risk(cands, r_feats, max_interruption_risk=0.65)
    assert preds[0].model_source == "rule_risk_baseline"
    assert preds[0].risk_category == "safety_critical"
    assert preds[0].reject_recommendation is True
    assert "REJECTED" in preds[0].explanation

    assert preds[1].risk_category == "safe"
    assert preds[1].reject_recommendation is False

    assert preds[2].risk_category == "emotional_sensitive"
    assert preds[2].reject_recommendation is True


def test_mid_word_dialogue_disruption_detected() -> None:
    cand = CandidateWindow(0, 10.0, 5.0, 15.0, 0.5, "stage2_heuristic", [], {}, "Speaking continuously")
    ant = AnticipationPrediction(0, "mystery_reveal", 0.6, 14.0, 0.6, {}, "baseline_heuristic")
    opp = AdOpportunityPrediction(0, 0.5, "moderate_curiosity", 10.0, (8.0, 12.0), 4.0, "rule_baseline")
    segs = [
        TranscriptSegment(
            0,
            7.5,
            12.5,
            "Now pay close attention to this critical formula right here",
            -0.2,
            0.01,
            [TranscriptWord("attention", 9.8, 10.3, 0.95)],
        )
    ]
    r_feats = extract_risk_features([cand], [ant], [opp], transcript_segments=segs)
    assert r_feats[0].feature_map["mid_sentence_break_risk"] == pytest.approx(1.0)
    assert r_feats[0].feature_map["speech_density_around_insert"] == pytest.approx(1.0)


def test_risk_classifier_fit_save_load_and_guards(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n_feat = len(RISK_FEATURE_NAMES)
    high_risk = rng.normal(0.85, 0.08, (18, n_feat)).astype(np.float32)
    safe = rng.normal(0.10, 0.08, (18, n_feat)).astype(np.float32)
    x = np.vstack([high_risk, safe])
    y = np.array([1] * 18 + [0] * 18)

    clf = RiskClassifierBaseline(n_estimators=25, max_depth=3)
    with pytest.raises(RuntimeError):
        clf.predict_risk_proba(x[:2])
    with pytest.raises(ValueError):
        clf.save(tmp_path / "untrained_risk.ubj")

    clf.fit(x, y, dataset_version="pilot_risk_v1")
    ckpt_path = clf.save(tmp_path / "risk_clf.ubj")
    reloaded = RiskClassifierBaseline.load(ckpt_path)
    assert np.allclose(clf.predict_risk_proba(x), reloaded.predict_risk_proba(x), atol=1e-5)

    # Test trained classifier mode via predict_interruption_risk
    cand = CandidateWindow(0, 10.0, 5.0, 15.0, 0.8, "stage2_heuristic", [], {}, "Safe unboxing pause")
    ant = AnticipationPrediction(0, "unboxing_reveal", 0.8, 13.0, 0.8, {}, "baseline_heuristic")
    opp = AdOpportunityPrediction(0, 0.8, "prime_pre_reveal", 10.0, (8.0, 12.0), 3.0, "rule_baseline")
    r_feats = extract_risk_features([cand], [ant], [opp])
    preds = predict_interruption_risk([cand], r_feats, classifier_path=ckpt_path)
    assert preds[0].model_source == "trained_risk_classifier"

    # Tampered metadata rejected
    meta_path = ckpt_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["trained_samples"] = 0
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        RiskClassifierBaseline.load(ckpt_path)

