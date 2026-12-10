"""Baseline rule assessment and XGBoost classifier for Interruption Risk (Model C)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from xgboost import XGBClassifier

from ml.interruption_risk.features import RISK_FEATURE_NAMES


RISK_CATEGORIES: tuple[str, ...] = (
    "safe",
    "safety_critical",
    "educational_instruction",
    "emotional_sensitive",
    "critical_action",
    "mid_dialogue_disruption",
)

_SAFETY_RE = re.compile(
    r"\b(warning|danger|safety|caution|hazard|protective|injury|emergency|toxic|voltage|do not)\b",
    re.IGNORECASE,
)
_EDU_RE = re.compile(
    r"\b(step\s*\d+|step by step|formula|equation|tutorial|definition|theorem|remember this|key rule)\b",
    re.IGNORECASE,
)
_EMOTIONAL_RE = re.compile(
    r"\b(died|passed away|grief|funeral|crying|tears|heartbroken|trauma|apologize|diagnosis)\b",
    re.IGNORECASE,
)


def infer_risk_category_and_explanation(
    feature_map: dict[str, float],
    transcript_excerpt: str = "",
) -> tuple[str, float, str]:
    """Compute interpretable domain risk breakdown and baseline heuristic score."""
    txt_risk = float(feature_map.get("text_risk_sim", 0.0))
    kw_density = float(feature_map.get("risk_keyword_density", 0.0))
    vis_max = float(feature_map.get("visual_risk_prompt_max", 0.0))
    vis_safety = float(feature_map.get("safety_warning_visual_score", 0.0))
    vis_edu = float(feature_map.get("tutorial_diagram_visual_score", 0.0))
    vis_emo = float(feature_map.get("emotional_moment_visual_score", 0.0))
    vis_act = float(feature_map.get("intense_action_visual_score", 0.0))
    mid_sent = float(feature_map.get("mid_sentence_break_risk", 0.0))
    speech_dens = float(feature_map.get("speech_density_around_insert", 0.0))
    audio_spike = float(feature_map.get("audio_energy_spike", 0.0))
    climax_prox = float(feature_map.get("climax_proximity_risk", 0.0))

    safety_hits = len(_SAFETY_RE.findall(transcript_excerpt))
    edu_hits = len(_EDU_RE.findall(transcript_excerpt))
    emo_hits = len(_EMOTIONAL_RE.findall(transcript_excerpt))

    safety_score = min(
        1.0,
        max(vis_safety, 0.55 * txt_risk + 0.45 * min(1.0, safety_hits * 0.45 + kw_density)),
    )
    edu_score = min(
        1.0,
        max(vis_edu, 0.45 * txt_risk + 0.50 * min(1.0, edu_hits * 0.45)),
    )
    emo_score = min(
        1.0,
        max(vis_emo, 0.50 * txt_risk + 0.50 * min(1.0, emo_hits * 0.50)),
    )
    action_score = min(1.0, 0.55 * vis_act + 0.25 * audio_spike + 0.20 * climax_prox)
    dialogue_score = min(1.0, 0.65 * mid_sent + 0.35 * speech_dens)

    domain_scores = {
        "safety_critical": safety_score,
        "emotional_sensitive": emo_score,
        "educational_instruction": edu_score,
        "critical_action": action_score,
        "mid_dialogue_disruption": dialogue_score,
    }
    top_cat, top_val = max(domain_scores.items(), key=lambda kv: kv[1])

    # Prevent severe visual/text risk from being washed out by averaging
    composite = max(
        top_val,
        0.30 * vis_max + 0.30 * txt_risk + 0.20 * mid_sent + 0.20 * climax_prox,
    )
    risk_score = round(float(np.clip(composite, 0.0, 1.0)), 4)

    if risk_score < 0.35:
        return (
            "safe",
            risk_score,
            "Low interruption risk: no active safety/educational/emotional cues or mid-word break.",
        )

    reasons: list[str] = []
    if safety_score >= 0.45:
        reasons.append(f"safety/warning cues ({safety_score:.2f})")
    if emo_score >= 0.45:
        reasons.append(f"emotional/sensitive content ({emo_score:.2f})")
    if edu_score >= 0.45:
        reasons.append(f"educational instruction ({edu_score:.2f})")
    if action_score >= 0.45:
        reasons.append(f"critical action/climax proximity ({action_score:.2f})")
    if dialogue_score >= 0.45:
        reasons.append(f"mid-dialogue speech disruption ({dialogue_score:.2f})")
    if not reasons:
        reasons.append(f"elevated multimodal risk ({risk_score:.2f})")

    return top_cat, risk_score, f"Elevated interruption risk due to {', '.join(reasons)}."


class RiskClassifierBaseline:
    """XGBoost binary classifier predicting high interruption-risk probability."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.08,
        random_state: int = 42,
    ) -> None:
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
        )
        self.trained_samples: int = 0
        self.dataset_version: str = "untrained"
        self.metrics: dict[str, float] = {}

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        dataset_version: str = "pilot_v1",
        metrics: dict[str, float] | None = None,
    ) -> RiskClassifierBaseline:
        """Fit binary interruption-risk classifier (1 = high-risk/reject, 0 = safe)."""
        if features.ndim != 2 or features.shape[1] != len(RISK_FEATURE_NAMES):
            raise ValueError(
                f"Expected features shape (N, {len(RISK_FEATURE_NAMES)}), got {features.shape}."
            )
        if features.shape[0] < 2 or len(np.unique(labels)) < 2:
            raise ValueError("RiskClassifierBaseline requires >=2 samples with >=2 classes.")

        self.model.fit(features, labels)
        self.trained_samples = int(features.shape[0])
        self.dataset_version = dataset_version
        self.metrics = metrics or {}
        return self

    def predict_risk_proba(self, features: np.ndarray) -> np.ndarray:
        """Return probability of high interruption risk in [0, 1]."""
        if self.trained_samples <= 0:
            raise RuntimeError("RiskClassifierBaseline has not been trained.")
        if features.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        probs = self.model.predict_proba(features)[:, 1]
        return np.clip(probs, 0.0, 1.0).astype(np.float32)

    def save(self, model_path: Path) -> Path:
        """Save XGBoost risk model and companion provenance metadata."""
        if self.trained_samples <= 0:
            raise ValueError("Refusing to save an untrained RiskClassifierBaseline.")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(model_path))
        meta_path = model_path.with_suffix(".meta.json")
        meta_payload: dict[str, Any] = {
            "trained_samples": self.trained_samples,
            "dataset_version": self.dataset_version,
            "feature_names": list(RISK_FEATURE_NAMES),
            "metrics": self.metrics,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        return model_path

    @classmethod
    def load(cls, model_path: Path) -> RiskClassifierBaseline:
        """Load and validate a trained RiskClassifierBaseline checkpoint."""
        if not model_path.exists():
            raise FileNotFoundError(f"Risk classifier checkpoint not found: {model_path}")
        meta_path = model_path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise ValueError(f"Missing provenance metadata file: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        trained_samples = int(meta.get("trained_samples", 0))
        if trained_samples <= 0:
            raise ValueError("Risk checkpoint is not marked as trained (trained_samples <= 0).")
        if tuple(meta.get("feature_names", ())) != RISK_FEATURE_NAMES:
            raise ValueError("Risk checkpoint feature schema mismatch.")

        instance = cls()
        instance.model.load_model(str(model_path))
        instance.trained_samples = trained_samples
        instance.dataset_version = str(meta.get("dataset_version", "unknown"))
        instance.metrics = dict(meta.get("metrics", {}))
        return instance

