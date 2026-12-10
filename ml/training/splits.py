"""Leak-free video-level and creator-level dataset splitting utilities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

from ml.training.annotations import AnnotationRecord


@dataclass(frozen=True)
class DatasetSplits:
    """Disjoint train, validation, and test annotation partitions."""

    train: list[AnnotationRecord]
    val: list[AnnotationRecord]
    test: list[AnnotationRecord]
    group_key: str

    def summary(self) -> dict[str, dict[str, int]]:
        """Return record and unique video counts per split."""
        return {
            "train": {
                "records": len(self.train),
                "videos": len({r.video_id for r in self.train}),
            },
            "val": {
                "records": len(self.val),
                "videos": len({r.video_id for r in self.val}),
            },
            "test": {
                "records": len(self.test),
                "videos": len({r.video_id for r in self.test}),
            },
        }


def _group_id(rec: AnnotationRecord, group_by_creator: bool) -> str:
    if group_by_creator and rec.creator_id:
        return f"creator:{rec.creator_id}"
    return f"video:{rec.video_id}"


def assert_zero_video_leakage(splits: DatasetSplits) -> None:
    """Raise ``ValueError`` if any video_id or creator_id overlaps across splits."""
    train_vids = {r.video_id for r in splits.train}
    val_vids = {r.video_id for r in splits.val}
    test_vids = {r.video_id for r in splits.test}

    tv = train_vids & val_vids
    tt = train_vids & test_vids
    vt = val_vids & test_vids
    if tv or tt or vt:
        raise ValueError(
            f"Data leakage detected across splits! Overlap train&val={tv}, train&test={tt}, val&test={vt}"
        )

    if splits.group_key == "creator_or_video":
        tr_c = {r.creator_id for r in splits.train if r.creator_id}
        va_c = {r.creator_id for r in splits.val if r.creator_id}
        te_c = {r.creator_id for r in splits.test if r.creator_id}
        if (tr_c & va_c) or (tr_c & te_c) or (va_c & te_c):
            raise ValueError("Creator leakage detected across dataset splits.")


def split_annotations_by_video(
    records: Sequence[AnnotationRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_by_creator: bool = True,
) -> DatasetSplits:
    """Deterministically split annotations strictly at the video (or creator) level.

    Never splits frames or overlapping segments from the same video across
    train/val/test partitions.
    """
    if not records:
        return DatasetSplits(train=[], val=[], test=[], group_key="video")

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-4:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    grouped: dict[str, list[AnnotationRecord]] = {}
    for rec in records:
        gid = _group_id(rec, group_by_creator)
        grouped.setdefault(gid, []).append(rec)

    # Deterministic hash sort based on (seed, group_id)
    ordered_groups = sorted(
        grouped.keys(),
        key=lambda g: hashlib.sha256(f"{seed}:{g}".encode("utf-8")).hexdigest(),
    )

    n_groups = len(ordered_groups)
    if n_groups < 3:
        raise ValueError(
            f"Need at least 3 distinct video/creator groups to form train/val/test splits (got {n_groups})."
        )

    n_train = max(1, int(round(n_groups * train_ratio)))
    n_val = max(1, int(round(n_groups * val_ratio)))
    if n_train + n_val >= n_groups:
        n_train = max(1, n_groups - 2)
        n_val = 1

    train_groups = set(ordered_groups[:n_train])
    val_groups = set(ordered_groups[n_train : n_train + n_val])
    test_groups = set(ordered_groups[n_train + n_val :])

    train: list[AnnotationRecord] = []
    val: list[AnnotationRecord] = []
    test: list[AnnotationRecord] = []

    for gid, recs in grouped.items():
        if gid in train_groups:
            train.extend(recs)
        elif gid in val_groups:
            val.extend(recs)
        elif gid in test_groups:
            test.extend(recs)

    splits = DatasetSplits(
        train=train,
        val=val,
        test=test,
        group_key="creator_or_video" if group_by_creator else "video",
    )
    assert_zero_video_leakage(splits)
    return splits

