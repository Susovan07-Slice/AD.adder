"""PyTorch training and validation calibration for Model A and Model B neural models."""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from ml.ad_scoring.neural_ranker import (
    AdOpportunityNet,
    OpportunityNetConfig,
    save_opportunity_checkpoint,
)
from ml.anticipation.model import (
    AnticipationModelConfig,
    EventAnticipationTransformer,
    save_anticipation_checkpoint,
)
from ml.core.device import DeviceManager
from ml.training.dataset_builder import TrainingSampleBundle
from ml.training.mlflow_utils import configure_mlflow_experiment


@dataclass(frozen=True)
class NeuralTrainingReport:
    """Trained checkpoint path, validation metrics, and MLflow run metadata."""

    checkpoint_path: str
    epochs_trained: int
    best_val_loss: float
    val_metrics: dict[str, float]
    mlflow_run_id: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return asdict(self)


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_anticipation_transformer(
    train_bundle: TrainingSampleBundle,
    val_bundle: TrainingSampleBundle,
    checkpoint_path: Path,
    device_manager: DeviceManager,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    model_config: AnticipationModelConfig | None = None,
    dataset_version: str = "pilot_v1",
    tracking_uri: str | None = None,
    experiment_name: str = "ad_adder_anticipation",
    seed: int = 42,
) -> NeuralTrainingReport:
    """Train Model A ``EventAnticipationTransformer`` with MLflow tracking."""
    if train_bundle.size < 1:
        raise ValueError("Need at least 1 training sample to train Model A.")
    set_global_seed(seed)

    cfg = model_config or AnticipationModelConfig()
    model = EventAnticipationTransformer(cfg).to(device_manager.torch_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_ds = TensorDataset(
        torch.from_numpy(train_bundle.sequences),
        torch.from_numpy(train_bundle.event_labels),
        torch.from_numpy(train_bundle.event_probs),
        torch.from_numpy(train_bundle.reveal_offset_fracs),
        torch.from_numpy(train_bundle.anticipation_targets),
    )
    train_loader = DataLoader(train_ds, batch_size=max(1, batch_size), shuffle=True)

    configure_mlflow_experiment(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        default_dir=checkpoint_path.parent.parent / "mlflow",
    )

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_metrics: dict[str, float] = {}

    with mlflow.start_run(run_name=f"model_a_transformer_{dataset_version}") as run:
        mlflow.log_params(
            {
                "dataset_version": dataset_version,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "seed": seed,
                "train_samples": train_bundle.size,
                "val_samples": val_bundle.size,
                **cfg.to_dict(),
            }
        )

        for epoch in range(1, epochs + 1):
            model.train()
            tr_losses: list[float] = []
            for seq_b, ev_cls_b, ev_prob_b, rev_b, ant_b in train_loader:
                seq_b = seq_b.to(device_manager.torch_device)
                ev_cls_b = ev_cls_b.to(device_manager.torch_device)
                ev_prob_b = ev_prob_b.to(device_manager.torch_device)
                rev_b = rev_b.to(device_manager.torch_device)
                ant_b = ant_b.to(device_manager.torch_device)

                with device_manager.autocast_context():
                    out = model(seq_b)
                    loss_cls = F.cross_entropy(out["event_logits"], ev_cls_b)
                    loss_prob = F.binary_cross_entropy(
                        out["event_prob"].clamp(1e-5, 1.0 - 1e-5), ev_prob_b
                    )
                    loss_rev = F.smooth_l1_loss(out["reveal_offset_frac"], rev_b)
                    loss_ant = F.smooth_l1_loss(out["anticipation_score"], ant_b)
                    loss = loss_cls + 0.5 * loss_prob + loss_rev + 0.5 * loss_ant

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                tr_losses.append(float(loss.item()))

            train_loss = float(np.mean(tr_losses))

            # Validation evaluation
            val_loss = train_loss
            val_metrics: dict[str, float] = {}
            if val_bundle.size > 0:
                model.eval()
                with torch.no_grad():
                    v_seq = torch.from_numpy(val_bundle.sequences).to(device_manager.torch_device)
                    v_cls = torch.from_numpy(val_bundle.event_labels).to(device_manager.torch_device)
                    v_prob = torch.from_numpy(val_bundle.event_probs).to(device_manager.torch_device)
                    v_rev = torch.from_numpy(val_bundle.reveal_offset_fracs).to(device_manager.torch_device)
                    v_ant = torch.from_numpy(val_bundle.anticipation_targets).to(device_manager.torch_device)
                    v_out = model(v_seq)
                    val_loss = float(
                        (
                            F.cross_entropy(v_out["event_logits"], v_cls)
                            + 0.5 * F.binary_cross_entropy(v_out["event_prob"].clamp(1e-5, 1.0 - 1e-5), v_prob)
                            + F.smooth_l1_loss(v_out["reveal_offset_frac"], v_rev)
                            + 0.5 * F.smooth_l1_loss(v_out["anticipation_score"], v_ant)
                        ).item()
                    )
                    pred_cls = v_out["event_logits"].argmax(dim=-1).cpu().numpy()
                    pred_rev = v_out["reveal_offset_frac"].cpu().numpy() * cfg.max_reveal_horizon_sec
                    true_rev = val_bundle.reveal_offset_fracs * cfg.max_reveal_horizon_sec
                    val_metrics = {
                        "val_loss": round(val_loss, 4),
                        "val_event_acc": round(float(accuracy_score(val_bundle.event_labels, pred_cls)), 4),
                        "val_event_f1": round(
                            float(f1_score(val_bundle.event_labels, pred_cls, average="macro", zero_division=0)),
                            4,
                        ),
                        "val_reveal_mae_sec": round(float(np.mean(np.abs(pred_rev - true_rev))), 4),
                    }

            mlflow.log_metrics({"train_loss": round(train_loss, 4), **val_metrics}, step=epoch)
            if val_loss <= best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                best_metrics = val_metrics

        model.load_state_dict(best_state)
        saved_path = save_anticipation_checkpoint(
            checkpoint_path=checkpoint_path,
            model=model,
            trained_epochs=epochs,
            metrics=best_metrics,
            dataset_version=dataset_version,
        )
        mlflow.log_artifact(str(saved_path))
        run_id = run.info.run_id

    device_manager.clear_cache()
    return NeuralTrainingReport(
        checkpoint_path=str(saved_path),
        epochs_trained=epochs,
        best_val_loss=round(best_val_loss, 4),
        val_metrics=best_metrics,
        mlflow_run_id=run_id,
    )


def train_opportunity_neural(
    train_bundle: TrainingSampleBundle,
    val_bundle: TrainingSampleBundle,
    checkpoint_path: Path,
    device_manager: DeviceManager,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-3,
    model_config: OpportunityNetConfig | None = None,
    dataset_version: str = "pilot_v1",
    tracking_uri: str | None = None,
    experiment_name: str = "ad_adder_opportunity",
    seed: int = 42,
) -> NeuralTrainingReport:
    """Train and temperature-calibrate Model B ``AdOpportunityNet`` with MLflow logging."""
    if train_bundle.size < 2:
        raise ValueError("Need at least 2 training samples to train Model B neural ranker.")
    set_global_seed(seed)

    # Fit feature standardization statistics strictly on train split (zero leakage)
    feat_mean = train_bundle.opp_features.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(train_bundle.opp_features.std(axis=0), 1e-5).astype(np.float32)

    x_train = (train_bundle.opp_features - feat_mean) / feat_std
    y_train = train_bundle.opp_labels.astype(np.float32)

    cfg = model_config or OpportunityNetConfig()
    model = AdOpportunityNet(cfg).to(device_manager.torch_device)
    # Train backbone weights first; calibrate log_temperature separately on val split
    backbone_params = [p for n, p in model.named_parameters() if n != "log_temperature"]
    optimizer = torch.optim.AdamW(backbone_params, lr=lr, weight_decay=1e-4)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=max(1, batch_size),
        shuffle=True,
    )

    configure_mlflow_experiment(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        default_dir=checkpoint_path.parent.parent / "mlflow",
    )

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    with mlflow.start_run(run_name=f"model_b_neural_{dataset_version}") as run:
        mlflow.log_params(
            {
                "dataset_version": dataset_version,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "seed": seed,
                "train_samples": train_bundle.size,
                "val_samples": val_bundle.size,
                **cfg.to_dict(),
            }
        )

        for epoch in range(1, epochs + 1):
            model.train()
            tr_losses: list[float] = []
            for xb, yb in train_loader:
                xb = xb.to(device_manager.torch_device)
                yb = yb.to(device_manager.torch_device)
                logits = model(xb)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                tr_losses.append(float(loss.item()))

            val_loss = float(np.mean(tr_losses))
            if val_bundle.size > 0:
                model.eval()
                vx = torch.from_numpy((val_bundle.opp_features - feat_mean) / feat_std).to(
                    device_manager.torch_device
                )
                vy = torch.from_numpy(val_bundle.opp_labels.astype(np.float32)).to(
                    device_manager.torch_device
                )
                with torch.no_grad():
                    val_loss = float(F.binary_cross_entropy_with_logits(model(vx), vy).item())

            mlflow.log_metrics({"train_loss": round(float(np.mean(tr_losses)), 4), "val_loss": round(val_loss, 4)}, step=epoch)
            if val_loss <= best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)

        # Post-hoc temperature scaling calibration on validation split
        val_metrics: dict[str, float] = {}
        if val_bundle.size > 0:
            vx = torch.from_numpy((val_bundle.opp_features - feat_mean) / feat_std).to(
                device_manager.torch_device
            )
            vy = torch.from_numpy(val_bundle.opp_labels.astype(np.float32)).to(
                device_manager.torch_device
            )
            cal_opt = torch.optim.Adam([model.log_temperature], lr=0.05)
            model.eval()
            for _ in range(30):
                cal_opt.zero_grad()
                scaled_logits = model(vx) / model.temperature
                nll = F.binary_cross_entropy_with_logits(scaled_logits, vy)
                nll.backward()
                cal_opt.step()

            with torch.no_grad():
                val_probs = model.predict_calibrated_proba(vx).cpu().numpy()
            val_preds = (val_probs >= 0.5).astype(np.int64)
            val_metrics = {
                "val_calibrated_nll": round(
                    float(
                        F.binary_cross_entropy_with_logits(
                            model(vx).detach() / model.temperature.detach(), vy
                        ).item()
                    ),
                    4,
                ),
                "val_accuracy": round(float(accuracy_score(val_bundle.opp_labels, val_preds)), 4),
                "val_f1": round(float(f1_score(val_bundle.opp_labels, val_preds, zero_division=0)), 4),
                "calibration_temperature": round(float(model.temperature.item()), 4),
            }
            if len(np.unique(val_bundle.opp_labels)) >= 2:
                val_metrics["val_roc_auc"] = round(
                    float(roc_auc_score(val_bundle.opp_labels, val_probs)), 4
                )
            mlflow.log_metrics(val_metrics)

        saved_path = save_opportunity_checkpoint(
            checkpoint_path=checkpoint_path,
            model=model,
            trained_epochs=epochs,
            feature_mean=feat_mean.tolist(),
            feature_std=feat_std.tolist(),
            metrics=val_metrics,
            dataset_version=dataset_version,
        )
        mlflow.log_artifact(str(saved_path))
        run_id = run.info.run_id

    device_manager.clear_cache()
    return NeuralTrainingReport(
        checkpoint_path=str(saved_path),
        epochs_trained=epochs,
        best_val_loss=round(best_val_loss, 4),
        val_metrics=val_metrics,
        mlflow_run_id=run_id,
    )

