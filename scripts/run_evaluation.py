"""CLI entry point for offline test-split evaluation and latency/VRAM benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.core.config import load_config
from ml.evaluation import benchmark_video_pipeline, evaluate_strategies_on_test_split
from ml.training import load_annotations_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate and benchmark AD.ADDER.")
    parser.add_argument(
        "--benchmark-video",
        type=Path,
        default=None,
        help="Optional MP4/MOV video path to profile speed, peak VRAM, and frame savings.",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="Verified test-split annotations JSONL for head-to-head strategy evaluation.",
    )
    parser.add_argument(
        "--video-manifest",
        type=Path,
        default=None,
        help="JSON mapping video_id -> local MP4/MOV path for test-split evaluation.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config override.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path to write evaluation JSON report.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.benchmark_video is None and args.annotations is None:
        raise SystemExit("Provide --benchmark-video and/or --annotations + --video-manifest.")

    cfg = load_config(config_path=args.config)
    report: dict[str, object] = {}

    if args.benchmark_video is not None:
        light = benchmark_video_pipeline(
            video_path=args.benchmark_video,
            cfg=cfg,
            mode="lightweight_stage1",
            force_recompute=True,
        )
        full = benchmark_video_pipeline(
            video_path=args.benchmark_video,
            cfg=cfg,
            mode="coarse_to_fine",
            force_recompute=True,
        )
        report["runtime_benchmark"] = {
            "lightweight_stage1": light.to_dict(),
            "coarse_to_fine": full.to_dict(),
        }

    if args.annotations is not None:
        if args.video_manifest is None:
            raise SystemExit("--video-manifest is required when --annotations is provided.")
        records = load_annotations_jsonl(args.annotations, require_human_verified=True)
        raw_manifest = json.loads(args.video_manifest.read_text(encoding="utf-8"))
        video_map = {k: Path(v) for k, v in raw_manifest.items()}
        report["strategy_comparison"] = evaluate_strategies_on_test_split(
            test_records=records,
            video_paths_by_id=video_map,
            cfg=cfg,
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

