"""Dataset annotation, leak-free splitting, feature bundling, and MLflow training."""

from ml.training.annotations import (
    AnnotationRecord,
    compute_annotator_agreement,
    load_annotations_jsonl,
    save_annotations_jsonl,
)
from ml.training.dataset_builder import TrainingSampleBundle, build_dataset_bundle
from ml.training.splits import (
    DatasetSplits,
    assert_zero_video_leakage,
    split_annotations_by_video,
)
from ml.training.train_baselines import BaselineTrainingReport, train_xgboost_baselines
from ml.training.train_neural import (
    NeuralTrainingReport,
    set_global_seed,
    train_anticipation_transformer,
    train_opportunity_neural,
)

__all__ = [
    "AnnotationRecord",
    "BaselineTrainingReport",
    "DatasetSplits",
    "NeuralTrainingReport",
    "TrainingSampleBundle",
    "assert_zero_video_leakage",
    "build_dataset_bundle",
    "compute_annotator_agreement",
    "load_annotations_jsonl",
    "save_annotations_jsonl",
    "set_global_seed",
    "split_annotations_by_video",
    "train_anticipation_transformer",
    "train_opportunity_neural",
    "train_xgboost_baselines",
]
