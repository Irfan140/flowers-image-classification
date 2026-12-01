"""Optuna objective for tuning the configured image classifier."""

from __future__ import annotations

import os
from typing import Any, Mapping

import torch

from src.data.dataloader import create_dataloaders
from src.models.cnn import build_model
from src.tracking.mlflow_utils import MLflowTracker
from src.training.loss import build_loss
from src.training.trainer import Trainer
from src.utils.seed import set_seed


def objective(trial: Any, config: Mapping[str, Any]) -> float:
    """Train one trial and return its final validation accuracy."""
    tuning_config = dict(config.get("tuning", {}))
    data_config = dict(config["data"])
    model_config = dict(config["model"])
    learning_rate = trial.suggest_float(
        "learning_rate",
        float(tuning_config.get("learning_rate_min", 1e-4)),
        float(tuning_config.get("learning_rate_max", 1e-2)),
        log=True,
    )
    batch_size = trial.suggest_categorical(
        "batch_size", list(tuning_config.get("batch_sizes", [32, 64, 128]))
    )
    dropout = trial.suggest_float(
        "dropout",
        float(tuning_config.get("dropout_min", 0.1)),
        float(tuning_config.get("dropout_max", 0.5)),
    )
    weight_decay = trial.suggest_float(
        "weight_decay",
        float(tuning_config.get("weight_decay_min", 1e-6)),
        float(tuning_config.get("weight_decay_max", 1e-3)),
        log=True,
    )

    set_seed(int(config.get("seed", 42)) + int(trial.number))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_workers = int(
        tuning_config.get("num_workers_per_trial", data_config.get("num_workers", 4))
    )
    loaders = create_dataloaders(
        data_config=data_config,
        batch_size=int(batch_size),
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        distributed=False,
        seed=int(config.get("seed", 42)),
    )
    model_config["dropout"] = dropout
    model_config["in_channels"] = loaders.in_channels
    model_config["num_classes"] = loaders.num_classes
    model = build_model(model_config).to(device)
    optimizer_name = str(config.get("optimizer", "adamw")).lower()
    optimizer_classes = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    if optimizer_name not in optimizer_classes:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    optimizer = optimizer_classes[optimizer_name](
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    tracker_config = dict(config.get("mlflow", {}))
    tracker = MLflowTracker(
        enabled=bool(tracker_config.get("enabled", True)),
        tracking_uri=tracker_config.get("tracking_uri"),
        experiment_name=f"{tracker_config.get('experiment_name', 'kaggle-image-cnn')}-tuning",
        run_name=f"trial-{trial.number}",
    )
    gpu_id = os.getenv("TUNING_GPU_ID")
    if not gpu_id:
        gpu_id = "cpu" if device.type == "cpu" else "visible-gpu-0"
    # MLflowTracker becomes a no-op if the remote tracking service is unavailable.
    with tracker:
        tracker.log_params(
            {
                "trial": trial.number,
                "learning_rate": learning_rate,
                "batch_size": int(batch_size),
                "dropout": dropout,
                "weight_decay": weight_decay,
                "optimizer": optimizer_name,
                "classes": len(loaders.class_names),
                "epochs": int(tuning_config.get("epochs", 10)),
                "device": str(device),
                "gpu_id": gpu_id,
                "num_workers": num_workers,
            }
        )
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=build_loss(str(config.get("loss", "cross_entropy"))),
            device=device,
            train_loader=loaders.train,
            val_loader=loaders.validation,
            tracker=tracker,
            mixed_precision=device.type == "cuda"
            and bool(config.get("mixed_precision", True)),
            grad_clip_norm=config.get("grad_clip_norm"),
            config=config,
        )
        result = trainer.fit(epochs=int(tuning_config.get("epochs", 10)))
    return float(result["last_metrics"].get("val_accuracy", 0.0))
