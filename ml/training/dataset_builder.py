"""Build aligned multimodal training arrays from cached video artifacts and annotations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ml.ad_scoring.features import OPPORTUNITY_FEATURE_NAMES, extract_opportunity_features
from ml.ad_scoring.predictor import AdOpportunityPrediction
from ml.anticipation.model import EVENT_CATEGORIES
from ml.anticipation.predictor import AnticipationPrediction
from ml.anticipation.sequence_builder import TOTAL_SEQUENCE_DIM, build_candidate_sequence
from ml.audio_processing.acoustic_features import AcousticFeaturesResult, AcousticWindow
from ml.audio_processing.transcriber import TranscriptSegment, TranscriptWord
from ml.event_detection.candidate_generator import CandidateWindow
from ml.feature_extraction.clip_extractor import ClipExtractionResult, FrameVisualSummary
from ml.feature_extraction.text_features import TextFeatureResult, TextSegmentSummary
from ml.interruption_risk.features import RISK_FEATURE_NAMES, extract_risk_features
from ml.training.annotations import AnnotationRecord
from ml.video_processing.scenes import SceneSegment


@dataclass(frozen=True)
class TrainingSampleBundle:
    """Aligned Model A, B, and C features and ground-truth labels for one split."""

    sequences: np.ndarray           # (N, T, TOTAL_SEQUENCE_DIM) float32
    opp_features: np.ndarray        # (N, 18) float32
    risk_features: np.ndarray       # (N, 12) float32
    event_labels: np.ndarray        # (N,) int64
    event_probs: np.ndarray         # (N,) float32
    reveal_offset_fracs: np.ndarray # (N,) float32
    anticipation_targets: np.ndarray # (N,) float32
    opp_labels: np.ndarray          # (N,) int64
    risk_labels: np.ndarray         # (N,) int64
    video_ids: list[str]

    @property
    def size(self) -> int:
        return int(self.sequences.shape[0])

    def save_npz(self, path: Path) -> Path:
        """Persist dataset split bundle to compressed NPZ."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            sequences=self.sequences,
            opp_features=self.opp_features,
            risk_features=self.risk_features,
            event_labels=self.event_labels,
            event_probs=self.event_probs,
            reveal_offset_fracs=self.reveal_offset_fracs,
            anticipation_targets=self.anticipation_targets,
            opp_labels=self.opp_labels,
            risk_labels=self.risk_labels,
            video_ids=np.array(self.video_ids),
        )
        return path

    @classmethod
    def load_npz(cls, path: Path) -> TrainingSampleBundle:
        """Load dataset split bundle from compressed NPZ."""
        data = np.load(path, allow_pickle=False)
        return cls(
            sequences=data["sequences"],
            opp_features=data["opp_features"],
            risk_features=data["risk_features"],
            event_labels=data["event_labels"],
            event_probs=data["event_probs"],
            reveal_offset_fracs=data["reveal_offset_fracs"],
            anticipation_targets=data["anticipation_targets"],
            opp_labels=data["opp_labels"],
            risk_labels=data["risk_labels"],
            video_ids=[str(v) for v in data["video_ids"].tolist()],
        )


def _read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_clip_result(artifact_dir: Path, tag: str) -> ClipExtractionResult | None:
    meta_p = artifact_dir / f"visual_features_{tag}.json"
    npz_p = artifact_dir / f"visual_features_{tag}.npz"
    if not (meta_p.exists() and npz_p.exists()):
        return None
    meta = _read_json(meta_p)
    arr = np.load(npz_p, allow_pickle=False)
    return ClipExtractionResult(
        model_name=meta["model_name"],
        pretrained=meta["pretrained"],
        device_used=meta["device_used"],
        embedding_dim=meta["embedding_dim"],
        prompt_ids=meta["prompt_ids"],
        timestamps_sec=arr["timestamps_sec"],
        embeddings=arr["embeddings"],
        prompt_similarities=arr["prompt_similarities"],
        frame_summaries=[FrameVisualSummary(**f) for f in meta["frames"]],
    )


def _load_video_cache(artifact_dir: Path) -> tuple[
    float,
    list[SceneSegment],
    AcousticFeaturesResult | None,
    list[TranscriptSegment],
    TextFeatureResult | None,
    list[ClipExtractionResult | None],
]:
    meta_p = artifact_dir / "metadata.json"
    duration = float(_read_json(meta_p)["duration_sec"]) if meta_p.exists() else 60.0

    scenes_p = artifact_dir / "scenes.json"
    scenes = [SceneSegment(**s) for s in _read_json(scenes_p)] if scenes_p.exists() else []

    ac_p = artifact_dir / "audio_features.json"
    acoustic: AcousticFeaturesResult | None = None
    if ac_p.exists():
        ac_raw = _read_json(ac_p)
        acoustic = AcousticFeaturesResult(
            has_audio=ac_raw["has_audio"],
            sample_rate=ac_raw["sample_rate"],
            duration_sec=ac_raw["duration_sec"],
            hop_duration_sec=ac_raw["hop_duration_sec"],
            chunk_duration_sec=ac_raw["chunk_duration_sec"],
            windows=[AcousticWindow(**w) for w in ac_raw["windows"]],
        )

    tr_p = artifact_dir / "transcript.json"
    tr_segs: list[TranscriptSegment] = []
    if tr_p.exists():
        tr_raw = _read_json(tr_p)
        tr_segs = [
            TranscriptSegment(
                segment_index=s["segment_index"],
                start_sec=s["start_sec"],
                end_sec=s["end_sec"],
                text=s["text"],
                avg_logprob=s["avg_logprob"],
                no_speech_prob=s["no_speech_prob"],
                words=[TranscriptWord(**w) for w in s.get("words", [])],
            )
            for s in tr_raw["segments"]
        ]

    txt_p = artifact_dir / "text_features.json"
    txt_npz = artifact_dir / "text_features.npz"
    text_feat: TextFeatureResult | None = None
    if txt_p.exists() and txt_npz.exists():
        t_raw = _read_json(txt_p)
        t_arr = np.load(txt_npz, allow_pickle=False)
        text_feat = TextFeatureResult(
            model_name=t_raw["model_name"],
            device_used=t_raw["device_used"],
            embedding_dim=t_raw["embedding_dim"],
            embeddings=t_arr["embeddings"],
            segments=[TextSegmentSummary(**s) for s in t_raw["segments"]],
        )

    visual_sources = [
        _load_clip_result(artifact_dir, "dense"),
        _load_clip_result(artifact_dir, "sparse"),
    ]
    return duration, scenes, acoustic, tr_segs, text_feat, visual_sources


def build_dataset_bundle(
    records: Sequence[AnnotationRecord],
    artifact_dir_by_video: Mapping[str, Path],
    seq_len: int = 16,
    max_reveal_horizon_sec: float = 15.0,
) -> TrainingSampleBundle:
    """Construct aligned Model A, B, and C tensors from verified annotations and cached features."""
    if not records:
        return TrainingSampleBundle(
            sequences=np.empty((0, seq_len, TOTAL_SEQUENCE_DIM), dtype=np.float32),
            opp_features=np.empty((0, len(OPPORTUNITY_FEATURE_NAMES)), dtype=np.float32),
            risk_features=np.empty((0, len(RISK_FEATURE_NAMES)), dtype=np.float32),
            event_labels=np.empty((0,), dtype=np.int64),
            event_probs=np.empty((0,), dtype=np.float32),
            reveal_offset_fracs=np.empty((0,), dtype=np.float32),
            anticipation_targets=np.empty((0,), dtype=np.float32),
            opp_labels=np.empty((0,), dtype=np.int64),
            risk_labels=np.empty((0,), dtype=np.int64),
            video_ids=[],
        )

    cat_to_idx = {cat: idx for idx, cat in enumerate(EVENT_CATEGORIES)}
    cache_mem: dict[str, tuple] = {}

    seq_list: list[np.ndarray] = []
    opp_list: list[np.ndarray] = []
    rsk_list: list[np.ndarray] = []
    ev_labels: list[int] = []
    ev_probs: list[float] = []
    rev_fracs: list[float] = []
    ant_targets: list[float] = []
    opp_labels: list[int] = []
    rsk_labels: list[int] = []
    vid_ids: list[str] = []

    for idx, rec in enumerate(records):
        art_dir = artifact_dir_by_video.get(rec.video_id)
        if art_dir is None or not art_dir.exists():
            raise FileNotFoundError(
                f"Missing cached artifact directory for annotated video_id '{rec.video_id}'."
            )
        if rec.video_id not in cache_mem:
            cache_mem[rec.video_id] = _load_video_cache(art_dir)
        duration, scenes, acoustic, tr_segs, text_feat, visual_sources = cache_mem[rec.video_id]

        peak_ts = float(rec.candidate_timestamp or rec.ideal_insertion_end)
        win_start = max(0.0, min(rec.anticipation_start, rec.ideal_insertion_start) - 2.0)
        win_end = min(duration, max(rec.reveal_timestamp + 2.0, rec.anticipation_end + 2.0))
        if win_end <= win_start:
            win_end = win_start + 2.0

        excerpt = " ".join(
            s.text for s in tr_segs if s.end_sec >= win_start and s.start_sec <= win_end
        ).strip()

        cand = CandidateWindow(
            candidate_id=idx,
            peak_timestamp_sec=peak_ts,
            window_start_sec=win_start,
            window_end_sec=win_end,
            heuristic_score=round(rec.ad_suitability / 3.0, 4),
            score_source="ground_truth_window",
            dominant_cues=[rec.event_category],
            signal_breakdown={},
            transcript_excerpt=excerpt,
        )

        seq = build_candidate_sequence(
            candidate=cand,
            visual_sources=visual_sources,
            acoustic=acoustic,
            text=text_feat,
            seq_len=seq_len,
        )

        # Anchor downstream B/C features around annotated ground-truth coordinates
        ant_proxy = AnticipationPrediction(
            candidate_id=idx,
            predicted_event=rec.event_category,
            event_probability=0.0 if rec.event_category == "no_upcoming_event" else 1.0,
            estimated_reveal_sec=rec.reveal_timestamp,
            anticipation_score=round(rec.ad_suitability / 3.0, 4),
            class_probabilities={},
            model_source="ground_truth_anchor",
        )
        insert_mid = round(0.5 * (rec.ideal_insertion_start + rec.ideal_insertion_end), 3)
        opp_proxy = AdOpportunityPrediction(
            candidate_id=idx,
            opportunity_probability=round(rec.ad_suitability / 3.0, 4),
            opportunity_category="ground_truth",
            recommended_timestamp_sec=insert_mid,
            recommended_insertion_window=(rec.ideal_insertion_start, rec.ideal_insertion_end),
            reveal_proximity_sec=max(0.0, rec.reveal_timestamp - insert_mid),
            model_source="ground_truth_anchor",
        )

        opp_feat = extract_opportunity_features(
            candidates=[cand],
            anticipation_preds=[ant_proxy],
            video_duration_sec=duration,
            visual_sources=visual_sources,
            acoustic=acoustic,
            text=text_feat,
            scenes=scenes,
        )[0]
        rsk_feat = extract_risk_features(
            candidates=[cand],
            anticipation_preds=[ant_proxy],
            opportunity_preds=[opp_proxy],
            visual_sources=visual_sources,
            acoustic=acoustic,
            text=text_feat,
            transcript_segments=tr_segs,
        )[0]

        seq_list.append(seq.features)
        opp_list.append(opp_feat.vector)
        rsk_list.append(rsk_feat.vector)

        ev_labels.append(cat_to_idx[rec.event_category])
        ev_probs.append(0.0 if rec.event_category == "no_upcoming_event" else 1.0)
        offset_sec = max(0.0, rec.reveal_timestamp - peak_ts)
        rev_fracs.append(float(np.clip(offset_sec / max_reveal_horizon_sec, 0.0, 1.0)))
        ant_targets.append(float(np.clip(rec.event_importance / 5.0, 0.0, 1.0)))
        opp_labels.append(1 if rec.is_positive_opportunity else 0)
        rsk_labels.append(1 if rec.is_high_risk else 0)
        vid_ids.append(rec.video_id)

    return TrainingSampleBundle(
        sequences=np.stack(seq_list, axis=0).astype(np.float32),
        opp_features=np.stack(opp_list, axis=0).astype(np.float32),
        risk_features=np.stack(rsk_list, axis=0).astype(np.float32),
        event_labels=np.array(ev_labels, dtype=np.int64),
        event_probs=np.array(ev_probs, dtype=np.float32),
        reveal_offset_fracs=np.array(rev_fracs, dtype=np.float32),
        anticipation_targets=np.array(ant_targets, dtype=np.float32),
        opp_labels=np.array(opp_labels, dtype=np.int64),
        risk_labels=np.array(rsk_labels, dtype=np.int64),
        video_ids=vid_ids,
    )

