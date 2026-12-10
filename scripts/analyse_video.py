"""CLI entry point for analyzing a local MP4/MOV video with AD.ADDER."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.audio_processing import run_audio_processing
from ml.core.config import load_config
from ml.core.device import DeviceManager
from ml.event_detection import run_candidate_generation_and_adaptive_sampling
from ml.feature_extraction import run_feature_extraction
from ml.ranking import analyze_video_end_to_end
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
    parser.add_argument(
        "--skip-audio",
        action="store_true",
        help="Skip Librosa/Faster-Whisper audio analysis.",
    )
    parser.add_argument(
        "--skip-features",
        action="store_true",
        help="Skip CLIP visual and transcript semantic feature extraction.",
    )
    parser.add_argument(
        "--skip-candidates",
        action="store_true",
        help="Skip Stage 2-3 candidate generation and adaptive dense sampling.",
    )
    parser.add_argument(
        "--skip-ranking",
        action="store_true",
        help="Skip Stage 5-6 prediction, final ranking, and preview clip export.",
    )
    return parser


def main() -> int:
    """Execute configured analysis stages and print JSON summary."""
    args = build_parser().parse_args()
    cfg = load_config(config_path=args.config)

    # Full end-to-end execution when no stage-skipping flags are passed
    if not (args.skip_audio or args.skip_features or args.skip_candidates or args.skip_ranking):
        result = analyze_video_end_to_end(
            video_path=args.input,
            cfg=cfg,
            output_dir=args.output_dir,
            force_recompute=args.force,
            generate_previews=True,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    device_manager = DeviceManager(
        requested_device=cfg.runtime.device,
        use_mixed_precision=cfg.runtime.use_mixed_precision,
        gpu_batch_size=cfg.runtime.gpu_batch_size,
        cpu_batch_size=cfg.runtime.cpu_batch_size,
    )

    video_artifacts = run_video_preprocessing(
        video_path=args.input,
        cfg=cfg,
        output_dir=args.output_dir,
        force_recompute=args.force,
    )
    summary: dict[str, object] = video_artifacts.to_dict()
    audio_artifacts = None
    transcript_segments = None

    if not args.skip_audio:
        audio_path = (
            Path(video_artifacts.audio.audio_path)
            if video_artifacts.audio.audio_path
            else None
        )
        audio_artifacts = run_audio_processing(
            video_id=video_artifacts.video_id,
            artifact_dir=Path(video_artifacts.artifact_dir),
            audio_wav_path=audio_path,
            has_audio=video_artifacts.metadata.has_audio,
            cfg=cfg,
            device_manager=device_manager,
            force_recompute=args.force,
        )
        summary["audio_analysis"] = audio_artifacts.to_dict()
        transcript_segments = audio_artifacts.transcript.segments

    feature_artifacts = None
    if not args.skip_features:
        feature_artifacts = run_feature_extraction(
            video_id=video_artifacts.video_id,
            artifact_dir=Path(video_artifacts.artifact_dir),
            frames=video_artifacts.sparse_frames,
            cfg=cfg,
            transcript_segments=transcript_segments,
            device_manager=device_manager,
            tag="sparse",
            force_recompute=args.force,
        )
        summary["feature_extraction"] = feature_artifacts.to_dict()

    if not args.skip_candidates and feature_artifacts is not None:
        candidate_artifacts = run_candidate_generation_and_adaptive_sampling(
            video_path=Path(video_artifacts.metadata.source_path),
            metadata=video_artifacts.metadata,
            artifact_dir=Path(video_artifacts.artifact_dir),
            sparse_frames=video_artifacts.sparse_frames,
            sparse_visual=feature_artifacts.visual,
            scenes=video_artifacts.scenes,
            cfg=cfg,
            acoustic=audio_artifacts.acoustic_features if audio_artifacts else None,
            text_features=feature_artifacts.text,
            transcript_segments=transcript_segments,
            device_manager=device_manager,
            extract_dense_clip=True,
            force_recompute=args.force,
        )
        summary["candidate_generation"] = candidate_artifacts.to_dict()

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
