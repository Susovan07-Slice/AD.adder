"""CLI entry point to train Models A, B, and C with leak-free video splits and MLflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.core.config import load_config
from ml.core.device import DeviceManager
from ml.training import (
    build_dataset_bundle,
    load_annotations_jsonl,
    split_annotations_by_video,
    train_anticipation_transformer,
    train_opportunity_neural,
    train_xgboost_baselines,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train AD.ADDER Models A, B, and C.")
    parser.add_argument("--annotations", type=Path, required=True, help="Verified annotations JSONL.")
    parser.add_argument(
        "--cache-manifest",
        type=Path,
        required=True,
        help="JSON mapping video_id -> cached artifact directory path.",
    )
    parser.add_argument("--dataset-version", type=str, default="pilot_v1")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cfg = load_config()
    dm = DeviceManager(
        requested_device=cfg.runtime.device,
        use_mixed_precision=cfg.runtime.use_mixed_precision,
    )

    records = load_annotations_jsonl(args.annotations, require_human_verified=True)
    splits = split_annotations_by_video(records, seed=args.seed)

    raw_map = json.loads(args.cache_manifest.read_text(encoding="utf-8"))
    artifact_map = {k: Path(v) for k, v in raw_map.items()}

    train_bundle = build_dataset_bundle(splits.train, artifact_map)
    val_bundle = build_dataset_bundle(splits.val, artifact_map)

    ckpt_dir = cfg.paths.models_dir / "checkpoints"
    cfg.paths.experiments_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{(cfg.paths.experiments_dir / 'mlflow.db').resolve().as_posix()}"

    xgb_report = train_xgboost_baselines(
        train_bundle=train_bundle,
        val_bundle=val_bundle,
        checkpoints_dir=ckpt_dir,
        dataset_version=args.dataset_version,
        tracking_uri=tracking_uri,
        seed=args.seed,
    )
    model_a_report = train_anticipation_transformer(
        train_bundle=train_bundle,
        val_bundle=val_bundle,
        checkpoint_path=ckpt_dir / "model_a_anticipation.pt",
        device_manager=dm,
        epochs=args.epochs,
        dataset_version=args.dataset_version,
        tracking_uri=tracking_uri,
        seed=args.seed,
    )
    model_b_report = train_opportunity_neural(
        train_bundle=train_bundle,
        val_bundle=val_bundle,
        checkpoint_path=ckpt_dir / "model_b_opportunity.pt",
        device_manager=dm,
        epochs=args.epochs,
        dataset_version=args.dataset_version,
        tracking_uri=tracking_uri,
        seed=args.seed,
    )

    summary = {
        "splits": splits.summary(),
        "xgboost_baselines": xgb_report.to_dict(),
        "model_a_transformer": model_a_report.to_dict(),
        "model_b_neural": model_b_report.to_dict(),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

