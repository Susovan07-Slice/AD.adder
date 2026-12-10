"""Phase 11 tests for annotation provenance, zero-leakage splits, and MLflow training."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ml.ad_scoring import extract_opportunity_features, predict_ad_opportunity
from ml.anticipation import (
    AnticipationModelConfig,
    build_candidate_sequence,
    predict_event_anticipation,
)
from ml.core.device import DeviceManager
from ml.event_detection.candidate_generator import CandidateWindow
from ml.feature_extraction.visual_prompts import DEFAULT_VISUAL_PROMPTS
from ml.interruption_risk import extract_risk_features, predict_interruption_risk
from ml.training import (
    AnnotationRecord,
    DatasetSplits,
    assert_zero_video_leakage,
    build_dataset_bundle,
    compute_annotator_agreement,
    load_annotations_jsonl,
    save_annotations_jsonl,
    split_annotations_by_video,
    train_anticipation_transformer,
    train_opportunity_neural,
    train_xgboost_baselines,
)


def _sample_record(
    video_id: str,
    event_category: str = "unboxing_reveal",
    ad_suitability: int = 3,
    interruption_risk: str = "low",
    verified: bool = True,
    annotator_id: str = "ann_1",
    creator_id: str | None = None,
) -> AnnotationRecord:
    return AnnotationRecord(
        video_id=video_id,
        creator_id=creator_id,
        event_category=event_category,
        anticipation_start=10.0,
        anticipation_end=15.0,
        reveal_timestamp=18.0,
        ideal_insertion_start=13.0,
        ideal_insertion_end=16.5,
        ad_suitability=ad_suitability,
        interruption_risk=interruption_risk,  # type: ignore[arg-type]
        event_importance=4,
        explanation="Pre-reveal curiosity pause before item is pulled from box.",
        annotator_id=annotator_id,
        annotation_source="human" if verified else "gemini_assisted",
        verified_by_human=verified,
    )


def _write_synthetic_cache_dir(art_dir: Path, positive: bool) -> Path:
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "metadata.json").write_text(json.dumps({"duration_sec": 30.0}), encoding="utf-8")
    (art_dir / "scenes.json").write_text(
        json.dumps([{"scene_index": 0, "start_sec": 0.0, "end_sec": 30.0, "duration_sec": 30.0, "start_frame": 0, "end_frame": 900}]),
        encoding="utf-8",
    )
    (art_dir / "audio_features.json").write_text(
        json.dumps(
            {
                "has_audio": True,
                "sample_rate": 16000,
                "duration_sec": 30.0,
                "hop_duration_sec": 1.0,
                "chunk_duration_sec": 30.0,
                "windows": [
                    {
                        "start_sec": float(t),
                        "end_sec": float(t + 1),
                        "rms_energy": 0.35 if positive else 0.10,
                        "rms_delta": 0.05,
                        "onset_strength": 0.4,
                        "spectral_centroid": 1200.0,
                        "spectral_flux": 0.2,
                        "zero_crossing_rate": 0.05,
                        "buildup_cue": 0.8 if positive else 0.1,
                    }
                    for t in range(30)
                ],
            }
        ),
        encoding="utf-8",
    )
    excerpt = (
        "Wait until you see what is inside this sealed box!"
        if positive
        else "Warning safety hazard do not touch high voltage."
    )
    (art_dir / "transcript.json").write_text(
        json.dumps(
            {
                "has_audio": True,
                "model_size": "tiny",
                "device_used": "cpu",
                "compute_type_used": "int8",
                "language": "en",
                "language_probability": 0.99,
                "duration_sec": 30.0,
                "segments": [
                    {
                        "segment_index": 0,
                        "start_sec": 12.0,
                        "end_sec": 17.0,
                        "text": excerpt,
                        "avg_logprob": -0.2,
                        "no_speech_prob": 0.01,
                        "words": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (art_dir / "text_features.json").write_text(
        json.dumps(
            {
                "model_name": "mock",
                "device_used": "cpu",
                "embedding_dim": 384,
                "segments": [
                    {
                        "segment_index": 0,
                        "start_sec": 12.0,
                        "end_sec": 17.0,
                        "text": excerpt,
                        "anticipation_sim": 0.85 if positive else 0.08,
                        "risk_sim": 0.05 if positive else 0.88,
                        "curiosity_keyword_hits": 3 if positive else 0,
                        "risk_keyword_hits": 0 if positive else 3,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    np.savez_compressed(art_dir / "text_features.npz", embeddings=np.zeros((1, 384), dtype=np.float16))

    prompt_ids = [p.prompt_id for p in DEFAULT_VISUAL_PROMPTS]
    frames = []
    for i, ts in enumerate([9.0, 12.0, 15.0, 18.0]):
        frames.append(
            {
                "frame_index": int(ts * 30),
                "timestamp_sec": ts,
                "sampling_mode": "sparse",
                "top_prompt_id": "unboxing_opening" if positive else "safety_warning",
                "top_prompt_group": "anticipation" if positive else "risk_sensitive",
                "top_prompt_score": 0.85,
                "anticipation_prompt_max": 0.85 if positive else 0.15,
                "reveal_prompt_max": 0.80 if (positive and ts >= 18.0) else 0.10,
                "risk_prompt_max": 0.05 if positive else 0.88,
                "visual_change_delta": 0.25 if positive else 0.05,
            }
        )
    (art_dir / "visual_features_sparse.json").write_text(
        json.dumps(
            {
                "model_name": "ViT-B-32",
                "pretrained": "mock",
                "device_used": "cpu",
                "embedding_dim": 512,
                "prompt_ids": prompt_ids,
                "frames": frames,
            }
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        art_dir / "visual_features_sparse.npz",
        timestamps_sec=np.array([9.0, 12.0, 15.0, 18.0]),
        embeddings=np.ones((4, 512), dtype=np.float16) * (0.1 if positive else -0.1),
        prompt_similarities=np.full((4, len(prompt_ids)), 0.1, dtype=np.float32),
    )
    return art_dir


def test_annotation_validation_provenance_and_agreement(tmp_path: Path) -> None:
    # Ideal insertion after reveal must fail
    with pytest.raises(ValueError):
        AnnotationRecord(
            video_id="v1",
            event_category="unboxing_reveal",
            anticipation_start=5.0,
            anticipation_end=10.0,
            reveal_timestamp=12.0,
            ideal_insertion_start=11.0,
            ideal_insertion_end=15.0,
            ad_suitability=3,
            interruption_risk="low",
            event_importance=4,
            explanation="Invalid post-reveal",
            annotator_id="a1",
            annotation_source="human",
            verified_by_human=True,
        )

    recs = [
        _sample_record("v1", annotator_id="a1", verified=True),
        _sample_record("v1", annotator_id="a2", verified=True),
        _sample_record("v2", annotator_id="gemini", verified=False),
    ]
    jsonl_p = save_annotations_jsonl(tmp_path / "ann.jsonl", recs)

    verified = load_annotations_jsonl(jsonl_p, require_human_verified=True)
    assert len(verified) == 2

    all_recs = load_annotations_jsonl(jsonl_p, require_human_verified=False)
    assert len(all_recs) == 3

    agreement = compute_annotator_agreement(verified)
    assert agreement["multi_annotated_events"] == 1
    assert agreement["event_category_agreement"] == 1.0
    assert agreement["binary_opportunity_agreement"] == 1.0


def test_video_and_creator_splits_zero_leakage() -> None:
    records = [
        _sample_record("v1", creator_id="c1"),
        _sample_record("v1", creator_id="c1"),
        _sample_record("v2", creator_id="c1"),  # Same creator as v1 -> must stay in same split
        _sample_record("v3", creator_id="c2"),
        _sample_record("v4", creator_id="c3"),
        _sample_record("v5", creator_id="c4"),
    ]
    splits = split_annotations_by_video(records, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
    assert_zero_video_leakage(splits)

    # Inject intentional leakage and confirm guard fails loudly
    leaky = DatasetSplits(train=[records[0]], val=[records[1]], test=[records[3]], group_key="video")
    with pytest.raises(ValueError):
        assert_zero_video_leakage(leaky)


def test_dataset_builder_mlflow_training_and_checkpoint_reload(tmp_path: Path) -> None:
    # 8 synthetic annotated videos (4 positive reveals, 4 high-risk negatives)
    records: list[AnnotationRecord] = []
    art_map: dict[str, Path] = {}
    for i in range(8):
        vid = f"vid_{i}"
        pos = i % 2 == 0
        records.append(
            _sample_record(
                video_id=vid,
                event_category="unboxing_reveal" if pos else "no_upcoming_event",
                ad_suitability=3 if pos else 0,
                interruption_risk="low" if pos else "high",
                verified=True,
            )
        )
        art_map[vid] = _write_synthetic_cache_dir(tmp_path / "cache" / vid, positive=pos)

    splits = split_annotations_by_video(
        records, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=11, group_by_creator=False
    )
    train_b = build_dataset_bundle(splits.train, art_map)
    val_b = build_dataset_bundle(splits.val, art_map)
    test_b = build_dataset_bundle(splits.test, art_map)

    assert train_b.size >= 4 and val_b.size >= 2 and test_b.size >= 2
    npz_path = train_b.save_npz(tmp_path / "bundles" / "train.npz")
    reloaded_b = train_b.load_npz(npz_path)
    assert np.allclose(reloaded_b.opp_features, train_b.opp_features)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve().as_posix()}"
    ckpt_dir = tmp_path / "checkpoints"
    dm = DeviceManager(requested_device="cpu")

    xgb_rep = train_xgboost_baselines(
        train_bundle=train_b,
        val_bundle=val_b,
        checkpoints_dir=ckpt_dir,
        dataset_version="synthetic_unit_v1",
        tracking_uri=tracking_uri,
    )
    assert Path(xgb_rep.opportunity_model_path).exists()
    assert Path(xgb_rep.risk_model_path).exists()

    mod_a_rep = train_anticipation_transformer(
        train_bundle=train_b,
        val_bundle=val_b,
        checkpoint_path=ckpt_dir / "model_a_anticipation.pt",
        device_manager=dm,
        epochs=3,
        batch_size=2,
        model_config=AnticipationModelConfig(d_model=64, nhead=4, num_layers=1, dim_feedforward=128),
        dataset_version="synthetic_unit_v1",
        tracking_uri=tracking_uri,
    )
    assert Path(mod_a_rep.checkpoint_path).exists()

    mod_b_rep = train_opportunity_neural(
        train_bundle=train_b,
        val_bundle=val_b,
        checkpoint_path=ckpt_dir / "model_b_opportunity.pt",
        device_manager=dm,
        epochs=4,
        batch_size=2,
        dataset_version="synthetic_unit_v1",
        tracking_uri=tracking_uri,
    )
    assert Path(mod_b_rep.checkpoint_path).exists()

    # Verify trained checkpoints plug cleanly back into Models A, B, and C predictors
    cand = CandidateWindow(0, 15.0, 10.0, 20.0, 0.8, "stage2_heuristic", [], {}, "Wait inside box")
    seq = build_candidate_sequence(cand, visual_sources=[], seq_len=16)
    a_preds = predict_event_anticipation(
        [cand], [seq], 30.0, dm, checkpoint_path=Path(mod_a_rep.checkpoint_path)
    )
    assert a_preds[0].model_source == "trained_transformer"

    opp_feats = extract_opportunity_features([cand], a_preds, 30.0)
    b_nn_preds = predict_ad_opportunity(
        [cand], a_preds, opp_feats, dm, neural_checkpoint_path=Path(mod_b_rep.checkpoint_path)
    )
    assert b_nn_preds[0].model_source == "trained_neural_opportunity"

    b_xgb_preds = predict_ad_opportunity(
        [cand], a_preds, opp_feats, dm, xgb_model_path=Path(xgb_rep.opportunity_model_path)
    )
    assert b_xgb_preds[0].model_source == "trained_xgboost"

    r_feats = extract_risk_features([cand], a_preds, b_nn_preds)
    c_preds = predict_interruption_risk(
        [cand], r_feats, classifier_path=Path(xgb_rep.risk_model_path)
    )
    assert c_preds[0].model_source == "trained_risk_classifier"


def test_annotate_dataset_cli(tmp_path: Path) -> None:
    recs = [_sample_record(f"v{i}") for i in range(6)]
    in_p = save_annotations_jsonl(tmp_path / "raw.jsonl", recs)
    splits_dir = tmp_path / "splits"

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/annotate_dataset.py",
            "--input",
            str(in_p),
            "--out-splits-dir",
            str(splits_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["splits"]["train"]["videos"] >= 1
    assert (splits_dir / "train.jsonl").exists()
    assert (splits_dir / "val.jsonl").exists()
    assert (splits_dir / "test.jsonl").exists()

