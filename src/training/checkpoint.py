"""Checkpoint persistence for training and resume support."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from src.utils.distributed import is_main_process, unwrap_model


class CheckpointManager:
    """Save last, best, and periodic model checkpoints."""

    def __init__(
        self,
        directory: str | Path,
        monitor: str = "val_accuracy",
        mode: str = "max",
        every_n_epochs: int = 5,
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        if every_n_epochs < 1:
            raise ValueError("every_n_epochs must be at least 1")
        self.directory = Path(directory)
        self.monitor = monitor
        self.mode = mode
        self.every_n_epochs = every_n_epochs
        self.best_metric = float("inf") if mode == "min" else float("-inf")

    @property
    def last_path(self) -> Path:
        return self.directory / "last.pth"

    @property
    def best_path(self) -> Path:
        return self.directory / "best.pth"

    def save(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metric: float | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> dict[str, Path]:
        """Persist checkpoint files for a completed one-indexed epoch."""
        if not is_main_process():
            return {}

        self.directory.mkdir(parents=True, exist_ok=True)
        improved = metric is not None and self._is_improved(float(metric))
        if improved:
            self.best_metric = float(metric)

        state: dict[str, Any] = {
            "model_state_dict": unwrap_model(model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_metric": self.best_metric,
            "monitor": self.monitor,
        }
        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None:
            state["scaler_state_dict"] = scaler.state_dict()
        if config is not None:
            state["config"] = dict(config)

        saved: dict[str, Path] = {}
        torch.save(state, self.last_path)
        saved["last"] = self.last_path
        if improved:
            torch.save(state, self.best_path)
            saved["best"] = self.best_path
        if epoch % self.every_n_epochs == 0:
            periodic_path = self.directory / f"checkpoint_epoch_{epoch}.pth"
            torch.save(state, periodic_path)
            saved["periodic"] = periodic_path
        return saved

    def load(
        self,
        path: str | Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        device: torch.device | str = "cpu",
        strict: bool = True,
    ) -> dict[str, Any]:
        """Restore states and return checkpoint metadata."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(checkpoint["model_state_dict"], strict=strict)
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if "best_metric" in checkpoint:
            self.best_metric = float(checkpoint["best_metric"])
        return checkpoint

    def _is_improved(self, metric: float) -> bool:
        if self.mode == "min":
            return metric < self.best_metric
        return metric > self.best_metric


def load_model_checkpoint(
    path: str | Path,
    model: nn.Module,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Load model weights from a saved training checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    unwrap_model(model).load_state_dict(checkpoint["model_state_dict"], strict=strict)
    return checkpoint
