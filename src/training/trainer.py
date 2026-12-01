"""Training loop for image classification."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Iterable

import torch
from torch import nn

from src.training.callbacks import Callback, CallbackList
from src.training.checkpoint import CheckpointManager
from src.utils.distributed import is_main_process, reduce_sum


class Trainer:
    """Train one classifier while keeping orchestration out of entry points."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device | str,
        train_loader: Iterable[Any],
        val_loader: Iterable[Any],
        *,
        checkpoint_manager: CheckpointManager | None = None,
        tracker: Any | None = None,
        scheduler: Any | None = None,
        mixed_precision: bool = False,
        grad_clip_norm: float | None = None,
        callbacks: Iterable[Callback] | None = None,
        config: Mapping[str, Any] | None = None,
        progress_label: str | None = None,
        print_epoch_progress: bool = False,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = torch.device(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.checkpoint_manager = checkpoint_manager
        self.tracker = tracker
        self.scheduler = scheduler
        self.grad_clip_norm = grad_clip_norm
        self.callbacks = CallbackList(callbacks)
        self.config = dict(config or {})
        self.progress_label = progress_label
        self.print_epoch_progress = print_epoch_progress
        self.should_stop = False
        self.history: list[dict[str, float]] = []
        self.best_epoch: int | None = None
        self.mixed_precision = mixed_precision and self.device.type == "cuda"
        self.autocast_device_type = "cuda" if self.device.type == "cuda" else "cpu"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.mixed_precision)

    def fit(self, epochs: int, start_epoch: int = 0) -> dict[str, Any]:
        """Run epochs and return training history and best result."""
        self.callbacks.on_train_start(self)
        for epoch_index in range(start_epoch, epochs):
            epoch = epoch_index + 1
            self._set_sampler_epoch(epoch_index)
            train_metrics = self.train_epoch()
            validation_metrics = self.validate()
            metrics = {**train_metrics, **validation_metrics}
            self._step_scheduler(metrics)

            saved = self._save_checkpoint(epoch, metrics)
            if "best" in saved:
                self.best_epoch = epoch
                if self.tracker is not None and is_main_process():
                    self.tracker.log_artifact(saved["best"], artifact_path="checkpoints")
            if self.tracker is not None and is_main_process():
                self.tracker.log_metrics(metrics, step=epoch)

            self.history.append({"epoch": float(epoch), **metrics})
            self.callbacks.on_epoch_end(self, epoch, metrics)
            self._print_epoch_metrics(epoch, epochs, metrics)
            if self.should_stop:
                break
        self.callbacks.on_train_end(self)
        best_metric = None
        if self.checkpoint_manager is not None:
            best_metric = self.checkpoint_manager.best_metric
        return {
            "history": self.history,
            "best_epoch": self.best_epoch,
            "best_metric": best_metric,
            "last_metrics": self.history[-1] if self.history else {},
        }

    def _print_epoch_metrics(
        self, epoch: int, total_epochs: int, metrics: Mapping[str, float],
    ) -> None:
        if not self.print_epoch_progress or not is_main_process():
            return
        label = f"[{self.progress_label}] " if self.progress_label else ""
        metric_text = " | ".join(
            f"{name}={value:.4f}" for name, value in metrics.items()
        )
        print(f"{label}Epoch {epoch}/{total_epochs} | {metric_text}", flush=True)

    def train_epoch(self) -> dict[str, float]:
        """Train the model over one full loader pass."""
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for images, targets in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=self.autocast_device_type,
                enabled=self.mixed_precision,
            ):
                logits = self.model(images)
                loss = self.criterion(logits, targets)
            self.scaler.scale(loss).backward()
            if self.grad_clip_norm is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip_norm,
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = targets.size(0)
            total_loss += loss.detach().item() * batch_size
            total_correct += (logits.argmax(dim=1) == targets).sum().item()
            total_samples += batch_size
        totals = torch.tensor(
            [total_loss, total_correct, total_samples],
            dtype=torch.float64,
            device=self.device,
        )
        totals = reduce_sum(totals).tolist()
        loss_sum, correct, samples = totals
        return {
            "train_loss": float(loss_sum / max(samples, 1)),
            "train_accuracy": float(correct / max(samples, 1)),
        }

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Evaluate the validation loader through the evaluation module."""
        from src.evaluation.evaluate import evaluate_model

        metrics = evaluate_model(
            model=self.model,
            dataloader=self.val_loader,
            device=self.device,
            criterion=self.criterion,
        )
        return {
            f"val_{name}": float(value)
            for name, value in metrics.items()
            if name in {"loss", "accuracy", "precision", "recall", "f1"}
        }

    def resume(self, path: str) -> int:
        """Restore a checkpoint and return the next zero-indexed epoch."""
        if self.checkpoint_manager is None:
            raise RuntimeError("A CheckpointManager is required to resume training.")
        checkpoint = self.checkpoint_manager.load(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            device=self.device,
        )
        return int(checkpoint["epoch"])

    def _set_sampler_epoch(self, epoch_index: int) -> None:
        sampler = getattr(self.train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch_index)

    def _save_checkpoint(
        self, epoch: int, metrics: Mapping[str, float],
    ) -> dict[str, Any]:
        if self.checkpoint_manager is None:
            return {}
        monitored_value = metrics.get(self.checkpoint_manager.monitor)
        return self.checkpoint_manager.save(
            model=self.model,
            optimizer=self.optimizer,
            epoch=epoch,
            metric=monitored_value,
            scheduler=self.scheduler,
            scaler=self.scaler,
            config=self.config,
        )

    def _step_scheduler(self, metrics: Mapping[str, float]) -> None:
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            monitor = "val_loss"
            if self.checkpoint_manager is not None:
                monitor = self.checkpoint_manager.monitor
            self.scheduler.step(metrics[monitor])
            return
        self.scheduler.step()
