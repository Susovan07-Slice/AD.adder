"""Custom dataset annotation schema, provenance tracking, and JSONL I/O."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field, model_validator

from ml.anticipation.model import EVENT_CATEGORIES


SuitabilityLabel = Literal[0, 1, 2, 3]  # 0=unsuitable, 1=weak, 2=good, 3=ideal
RiskLabel = Literal["low", "medium", "high"]
AnnotationSource = Literal["human", "gemini_assisted", "heuristic_assisted"]


class AnnotationRecord(BaseModel):
    """Single annotated candidate/event interval with full provenance."""

    video_id: str = Field(min_length=1)
    creator_id: str | None = None
    event_category: str = Field(min_length=1)
    anticipation_start: float = Field(ge=0.0)
    anticipation_end: float = Field(ge=0.0)
    candidate_timestamp: float | None = Field(default=None, ge=0.0)
    reveal_timestamp: float = Field(ge=0.0)
    ideal_insertion_start: float = Field(ge=0.0)
    ideal_insertion_end: float = Field(ge=0.0)
    ad_suitability: int = Field(ge=0, le=3)
    interruption_risk: RiskLabel
    event_importance: int = Field(ge=1, le=5)
    explanation: str = Field(min_length=3)
    annotator_id: str = Field(min_length=1)
    annotation_source: AnnotationSource
    verified_by_human: bool = False

    @model_validator(mode="after")
    def _validate_temporal_consistency(self) -> AnnotationRecord:
        if self.event_category not in EVENT_CATEGORIES:
            raise ValueError(
                f"Unknown event_category '{self.event_category}'. Expected one of {EVENT_CATEGORIES}."
            )
        if self.anticipation_end < self.anticipation_start:
            raise ValueError("anticipation_end must be >= anticipation_start.")
        if self.ideal_insertion_end < self.ideal_insertion_start:
            raise ValueError("ideal_insertion_end must be >= ideal_insertion_start.")
        if self.ideal_insertion_end > self.reveal_timestamp + 1e-3:
            raise ValueError(
                "ideal_insertion_end must not exceed reveal_timestamp (ad goes before reveal)."
            )
        if self.candidate_timestamp is None:
            self.candidate_timestamp = round(
                0.5 * (self.ideal_insertion_start + self.ideal_insertion_end), 3
            )
        return self

    @property
    def is_positive_opportunity(self) -> bool:
        """Binary target for opportunity classifiers (suitable >= 2 and not high risk)."""
        return self.ad_suitability >= 2 and self.interruption_risk != "high"

    @property
    def is_high_risk(self) -> bool:
        """Binary target for interruption-risk classifiers."""
        return self.interruption_risk == "high"


def load_annotations_jsonl(
    path: Path,
    require_human_verified: bool = True,
) -> list[AnnotationRecord]:
    """Load and validate annotations from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Annotations file not found: {path}")

    records: list[AnnotationRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
                rec = AnnotationRecord.model_validate(payload)
            except Exception as exc:
                raise ValueError(f"Invalid annotation at {path}:{line_no}: {exc}") from exc
            if require_human_verified and not rec.verified_by_human:
                continue
            records.append(rec)
    return records


def save_annotations_jsonl(path: Path, records: Sequence[AnnotationRecord]) -> Path:
    """Persist validated annotation records as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    return path


def compute_annotator_agreement(records: Sequence[AnnotationRecord]) -> dict[str, Any]:
    """Compute multi-annotator coverage and exact/binary agreement statistics."""
    by_key: dict[tuple[str, float], list[AnnotationRecord]] = {}
    for rec in records:
        ts_bucket = round(rec.reveal_timestamp, 0)
        by_key.setdefault((rec.video_id, ts_bucket), []).append(rec)

    multi_items = [grp for grp in by_key.values() if len({r.annotator_id for r in grp}) >= 2]
    if not multi_items:
        return {
            "total_records": len(records),
            "unique_annotators": len({r.annotator_id for r in records}),
            "multi_annotated_events": 0,
            "event_category_agreement": None,
            "binary_opportunity_agreement": None,
        }

    cat_agree = 0
    opp_agree = 0
    for grp in multi_items:
        if len({r.event_category for r in grp}) == 1:
            cat_agree += 1
        if len({r.is_positive_opportunity for r in grp}) == 1:
            opp_agree += 1

    n = len(multi_items)
    return {
        "total_records": len(records),
        "unique_annotators": len({r.annotator_id for r in records}),
        "multi_annotated_events": n,
        "event_category_agreement": round(cat_agree / n, 4),
        "binary_opportunity_agreement": round(opp_agree / n, 4),
    }

