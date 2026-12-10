"""CLI entry point for analyzing a local MP4/MOV video with AD.ADDER."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.core.config import load_config
from ml.video_processing import run_video_preprocessing


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for video analysis."""
    parser = argparse.ArgumentParser(
        description="Run AD.ADDER video preprocessing and analysis pipeline."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input MP4 or MOV video file.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to YAML config file (defaults to configs/default.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional explicit artifact directory (defaults to content-addressed cache).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute artifacts even if cached results exist.",
    )
    return parser


def main() -> int:
    """Execute configured preprocessing stages and print JSON summary."""
    args = build_parser().parse_args()
    cfg = load_config(config_path=args.config)
    artifacts = run_video_preprocessing(
        video_path=args.input,
        cfg=cfg,
        output_dir=args.output_dir,
        force_recompute=args.force,
    )
    print(json.dumps(artifacts.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

