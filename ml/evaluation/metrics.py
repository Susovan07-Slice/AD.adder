"""Evaluation metrics for ranking, event anticipation, localization, and interruption risk."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.training.annotations import AnnotationRecord


@dataclass(frozen=True)
class RankingMetrics:
    """Precision@K, Recall@K, and NDCG@K computed for a set of K cutoffs."""

    precision_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    positive_ground_truth_count: int
    prediction_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranking metrics to a JSON-compatible dictionary."""
        return {
            "precision_at_k": {str(k): v for k, v in self.precision_at_k.items()},
            "recall_at_k": {str(k): v for k, v in self.recall_at_k.items()},
            "ndcg_at_k": {str(k): v for k, v in self.ndcg_at_k.items()},
            "positive_ground_truth_count": self.positive_ground_truth_count,
            "prediction_count": self.prediction_count,
        }


def _match_predictions_to_ground_truth(
    predicted_timestamps: Sequence[float],
    positives: Sequence[AnnotationRecord],
    tolerance_sec: float,
) -> list[float]:
    """Greedily match ranked predictions 1-to-1 to positive ground-truth intervals.

    Returns graded relevance scores (``ad_suitability``) per prediction rank
    so duplicate predictions near the same event do not inflate Recall@K or NDCG@K.
    """
    matched_gt: set[int] = set()
    relevances: list[float] = []

    for pred_ts in predicted_timestamps:
        best_idx: int | None = None
        best_dist = float("inf")
        for gt_idx, rec in enumerate(positives):
            if gt_idx in matched_gt:
                continue
            win_start = rec.ideal_insertion_start - tolerance_sec
            win_end = rec.ideal_insertion_end + tolerance_sec
            if win_start <= pred_ts <= win_end:
                mid = 0.5 * (rec.ideal_insertion_start + rec.ideal_insertion_end)
                dist = abs(pred_ts - mid)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = gt_idx

        if best_idx is not None:
            matched_gt.add(best_idx)
            relevances.append(float(positives[best_idx].ad_suitability))
        else:
            relevances.append(0.0)

    return relevances


def _dcg(rels: Sequence[float]) -> float:
    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(rels))


def evaluate_video_ranking(
    predicted_timestamps: Sequence[float],
    ground_truth: Sequence[AnnotationRecord],
    k_values: Sequence[int] = (1, 3, 5),
    tolerance_sec: float = 3.0,
) -> RankingMetrics:
    """Compute Precision@K, Recall@K, and NDCG@K for one video."""
    positives = [r for r in ground_truth if r.is_positive_opportunity]
    relevances = _match_predictions_to_ground_truth(
        predicted_timestamps, positives, tolerance_sec=tolerance_sec
    )
    ideal_sorted = sorted((float(r.ad_suitability) for r in positives), reverse=True)

    p_at_k: dict[int, float] = {}
    r_at_k: dict[int, float] = {}
    ndcg_at_k: dict[int, float] = {}

    for k in k_values:
        if k <= 0:
            continue
        top_rels = relevances[:k]
        hits = sum(1 for r in top_rels if r > 0.0)
        p_at_k[k] = round(hits / float(k), 4)
        r_at_k[k] = round((hits / float(len(positives))) if positives else 0.0, 4)

        idcg = _dcg(ideal_sorted[:k])
        dcg = _dcg(top_rels)
        ndcg_at_k[k] = round((dcg / idcg) if idcg > 0.0 else 0.0, 4)

    return RankingMetrics(
        precision_at_k=p_at_k,
        recall_at_k=r_at_k,
        ndcg_at_k=ndcg_at_k,
        positive_ground_truth_count=len(positives),
        prediction_count=len(predicted_timestamps),
    )


def evaluate_corpus_ranking(
    predictions_by_video: Mapping[str, Sequence[float]],
    ground_truth_by_video: Mapping[str, Sequence[AnnotationRecord]],
    k_values: Sequence[int] = (1, 3, 5),
    tolerance_sec: float = 3.0,
) -> dict[str, Any]:
    """Macro-average Precision@K, Recall@K, and NDCG@K across evaluated videos."""
    video_ids = sorted(ground_truth_by_video.keys())
    if not video_ids:
        return {"videos_evaluated": 0, "precision_at_k": {}, "recall_at_k": {}, "ndcg_at_k": {}}

    per_video = [
        evaluate_video_ranking(
            predicted_timestamps=predictions_by_video.get(vid, ()),
            ground_truth=ground_truth_by_video[vid],
            k_values=k_values,
            tolerance_sec=tolerance_sec,
        )
        for vid in video_ids
    ]

    mean_p = {
        str(k): round(float(np.mean([m.precision_at_k[k] for m in per_video])), 4)
        for k in k_values
        if k > 0
    }
    mean_r = {
        str(k): round(float(np.mean([m.recall_at_k[k] for m in per_video])), 4)
        for k in k_values
        if k > 0
    }
    mean_n = {
        str(k): round(float(np.mean([m.ndcg_at_k[k] for m in per_video])), 4)
        for k in k_values
        if k > 0
    }
    return {
        "videos_evaluated": len(video_ids),
        "precision_at_k": mean_p,
        "recall_at_k": mean_r,
        "ndcg_at_k": mean_n,
    }


def evaluate_event_classification(
    y_true_events: Sequence[str],
    y_pred_events: Sequence[str],
) -> dict[str, float]:
    """Compute event prediction accuracy and macro-averaged F1 score."""
    if len(y_true_events) != len(y_pred_events):
        raise ValueError("y_true_events and y_pred_events must have equal length.")
    if not y_true_events:
        return {"event_accuracy": 0.0, "event_macro_f1": 0.0, "sample_count": 0}
    return {
        "event_accuracy": round(float(accuracy_score(y_true_events, y_pred_events)), 4),
        "event_macro_f1": round(
            float(f1_score(y_true_events, y_pred_events, average="macro", zero_division=0)),
            4,
        ),
        "sample_count": len(y_true_events),
    }


def evaluate_timestamp_localization(
    true_timestamps: Sequence[float],
    pred_timestamps: Sequence[float],
) -> dict[str, float]:
    """Compute MAE, RMSE, and median absolute localization error in seconds."""
    if len(true_timestamps) != len(pred_timestamps):
        raise ValueError("true_timestamps and pred_timestamps must have equal length.")
    if not true_timestamps:
        return {"mae_sec": 0.0, "rmse_sec": 0.0, "median_abs_error_sec": 0.0, "sample_count": 0}

    diffs = np.abs(np.array(true_timestamps, dtype=np.float64) - np.array(pred_timestamps, dtype=np.float64))
    return {
        "mae_sec": round(float(np.mean(diffs)), 4),
        "rmse_sec": round(float(np.sqrt(np.mean(diffs**2))), 4),
        "median_abs_error_sec": round(float(np.median(diffs)), 4),
        "sample_count": len(true_timestamps),
    }


def evaluate_interruption_risk(
    y_true_high_risk: Sequence[int],
    pred_risk_scores: Sequence[float],
    threshold: float = 0.65,
) -> dict[str, float]:
    """Compute binary interruption-risk classification metrics."""
    if len(y_true_high_risk) != len(pred_risk_scores):
        raise ValueError("y_true_high_risk and pred_risk_scores must have equal length.")
    if not y_true_high_risk:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "sample_count": 0}

    y_true = np.array(y_true_high_risk, dtype=np.int64)
    scores = np.array(pred_risk_scores, dtype=np.float64)
    y_pred = (scores >= threshold).astype(np.int64)

    metrics: dict[str, float] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "sample_count": int(len(y_true)),
    }
    if len(np.unique(y_true)) >= 2:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, scores)), 4)
    return metrics

