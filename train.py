"""Train a CNN on the configured Kaggle image dataset."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

from src.data.dataloader import create_dataloaders
from src.data.dataset import ensure_dataset_available
from src.models.cnn import build_model
from src.training.checkpoint import CheckpointManager
from src.training.loss import build_loss
from src.training.trainer import Trainer
from src.tracking.mlflow_utils import MLflowTracker, load_environment
from src.utils.config import load_pipeline_config
from src.utils.device import get_device
from src.utils.distributed import (
    barrier,
    cleanup_distributed,
    is_main_process,
    setup_distributed,
    wrap_distributed,
)
from src.utils.seed import set_seed


def run_training(
    config_path: str = "configs/train.yaml",
    overrides: Mapping[str, Any] | None = None,
    run_name: str | None = None,
    resume: str | None = None,
) -> dict[str, Any]:
    """Run one single or distributed training session."""
    load_environment()
    config = load_pipeline_config(config_path)
    config.update(dict(overrides or {}))
    state = setup_distributed()
    tracker: MLflowTracker | None = None
    try:
        if state.enabled and torch.cuda.is_available():
            device = torch.device("cuda", state.local_rank)
        else:
            device = get_device(str(config.get("device", "auto")))
        set_seed(int(config.get("seed", 42)))

        batch_size = int(config.get("batch_size", 128))
        distributed_config = dict(config.get("distributed", {}))
        batch_size_mode = str(distributed_config.get("batch_size_mode", "per_gpu"))
        if batch_size_mode not in {"global", "per_gpu"}:
            raise ValueError("distributed.batch_size_mode must be 'global' or 'per_gpu'.")
        if state.enabled and batch_size_mode == "global":
            if batch_size % state.world_size != 0:
                raise ValueError(
                    "Global batch_size must be divisible by the DDP world size; "
                    "set distributed.batch_size_mode to per_gpu to use a per-GPU value."
                )
            config["global_batch_size"] = batch_size
            batch_size //= state.world_size
            config["batch_size"] = batch_size
            if is_main_process():
                print(
                    f"Using global batch size {config['global_batch_size']} "
                    f"({batch_size} per GPU across {state.world_size} GPUs).",
                    flush=True,
                )

        data_config = config["data"]
        model_config = dict(config["model"])
        if "dropout" in config:
            model_config["dropout"] = config["dropout"]
        if state.enabled:
            # Rank zero downloads the data before the other workers load it.
            if is_main_process():
                ensure_dataset_available(data_config)
            barrier()

        loaders = create_dataloaders(
            data_config=data_config,
            batch_size=batch_size,
            num_workers=int(data_config.get("num_workers", 4)),
            pin_memory=bool(data_config.get("pin_memory", device.type == "cuda")),
            seed=int(config.get("seed", 42)),
        )
        model_config["in_channels"] = loaders.in_channels
        model_config["num_classes"] = loaders.num_classes
        config["model"] = model_config
        config["class_names"] = list(loaders.class_names)
        model = build_model(model_config).to(device)
        model = wrap_distributed(model, device, state)
        optimizer_name = str(config.get("optimizer", "adamw")).lower()
        optimizer_classes = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
        }
        if optimizer_name not in optimizer_classes:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
        optimizer = optimizer_classes[optimizer_name](
            model.parameters(),
            lr=float(config.get("learning_rate", 1e-3)),
            weight_decay=float(config.get("weight_decay", 1e-4)),
        )
        criterion = build_loss(str(config.get("loss", "cross_entropy")))
        output_dir = Path(config.get("output_dir", "outputs"))
        checkpoint_manager = CheckpointManager(
            directory=config.get("checkpoint_dir", output_dir / "checkpoints"),
            monitor=str(config.get("monitor_metric", "val_accuracy")),
            mode=str(config.get("monitor_mode", "max")),
            every_n_epochs=int(config.get("checkpoint_every", 5)),
        )
        tracker = MLflowTracker(
            enabled=bool(config.get("mlflow", {}).get("enabled", True)) and is_main_process(),
            tracking_uri=config.get("mlflow", {}).get("tracking_uri"),
            experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME")
            or str(config.get("mlflow", {}).get("experiment_name", "kaggle-image-cnn")),
            run_name=run_name,
        )
        if is_main_process():
            tracker.start_run()
            tracker.log_params(
                {
                    **{
                        key: value
                        for key, value in config.items()
                        if key not in {"data", "model", "mlflow", "tuning"}
                    },
                    **{f"model.{key}": value for key, value in model_config.items()},
                    **{f"data.{key}": value for key, value in data_config.items()},
                }
            )

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train_loader=loaders.train,
            val_loader=loaders.validation,
            checkpoint_manager=checkpoint_manager,
            tracker=tracker if is_main_process() else None,
            mixed_precision=bool(config.get("mixed_precision", True)),
            grad_clip_norm=config.get("grad_clip_norm"),
            config=config,
            progress_label=run_name or "training",
            print_epoch_progress=True,
        )
        resume_path = resume or config.get("resume") or config.get("resume_from")
        start_epoch = trainer.resume(str(resume_path)) if resume_path else 0
        result = trainer.fit(epochs=int(config.get("epochs", 30)), start_epoch=start_epoch)
        if is_main_process():
            print(json.dumps(result, indent=2))
        return result
    finally:
        if tracker is not None:
            tracker.end_run()
        cleanup_distributed()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the configured image classifier.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--params-file", default=None)
    parser.add_argument("--no-ddp", action="store_true")
    args = parser.parse_args()

    load_environment()
    config_path = Path(args.config).resolve()
    config = load_pipeline_config(config_path)
    distributed_config = dict(config.get("distributed", {}))
    should_launch_ddp = (
        not args.no_ddp
        and bool(distributed_config.get("enabled", False))
        and bool(distributed_config.get("use_all_gpus", True))
        and int(os.environ.get("WORLD_SIZE", "1")) == 1
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 1
    )
    if should_launch_ddp:
        gpu_count = torch.cuda.device_count()
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(gpu_count),
            str(Path(__file__).resolve()),
            "--config",
            str(config_path),
        ]
        if args.resume:
            command.extend(["--resume", str(Path(args.resume).resolve())])
        if args.params_file:
            command.extend(["--params-file", str(Path(args.params_file).resolve())])
        print(f"Launching DDP training across {gpu_count} GPUs.", flush=True)
        subprocess.run(command, cwd=config_path.parent.parent, check=True)
        return

    overrides: dict[str, Any] = {}
    if args.params_file:
        with Path(args.params_file).open("r", encoding="utf-8") as handle:
            overrides.update(json.load(handle))
    run_training(str(config_path), overrides=overrides, resume=args.resume)


if __name__ == "__main__":
    main()
