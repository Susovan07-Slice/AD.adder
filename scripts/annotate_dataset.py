"""CLI utilities for validating annotations, checking agreement, and video-level splitting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.training import (
    compute_annotator_agreement,
    load_annotations_jsonl,
    save_annotations_jsonl,
    split_annotations_by_video,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and split AD.ADDER annotations.")
    parser.add_argument("--input", type=Path, required=True, help="Input annotations JSONL path.")
    parser.add_argument(
        "--out-splits-dir",
        type=Path,
        default=None,
        help="Optional directory to write train.jsonl, val.jsonl, test.jsonl.",
    )
    parser.add_argument(
        "--include-unverified",
        action="store_true",
        help="Include unverified pre-labels when inspecting (not recommended for training).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    records = load_annotations_jsonl(
        args.input, require_human_verified=not args.include_unverified
    )
    agreement = compute_annotator_agreement(records)
    output: dict[str, object] = {"agreement": agreement}

    if args.out_splits_dir is not None and len({r.video_id for r in records}) >= 3:
        splits = split_annotations_by_video(records, seed=args.seed)
        save_annotations_jsonl(args.out_splits_dir / "train.jsonl", splits.train)
        save_annotations_jsonl(args.out_splits_dir / "val.jsonl", splits.val)
        save_annotations_jsonl(args.out_splits_dir / "test.jsonl", splits.test)
        output["splits"] = splits.summary()

    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

