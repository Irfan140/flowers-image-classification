"""Small, dependency-free training callbacks."""

from __future__ import annotations

from typing import Any, Iterable


class Callback:
    """Base class for optional trainer hooks."""

    def on_train_start(self, trainer: Any) -> None:
        """Run before the first epoch."""

    def on_epoch_end(
        self, trainer: Any, epoch: int, metrics: dict[str, float],
    ) -> None:
        """Run after each completed epoch."""

    def on_train_end(self, trainer: Any) -> None:
        """Run after training finishes."""


class CallbackList:
    """Dispatch lifecycle events to a collection of callbacks."""

    def __init__(self, callbacks: Iterable[Callback] | None = None) -> None:
        self.callbacks = list(callbacks or [])

    def on_train_start(self, trainer: Any) -> None:
        for callback in self.callbacks:
            callback.on_train_start(trainer)

    def on_epoch_end(
        self, trainer: Any, epoch: int, metrics: dict[str, float],
    ) -> None:
        for callback in self.callbacks:
            callback.on_epoch_end(trainer, epoch, metrics)

    def on_train_end(self, trainer: Any) -> None:
        for callback in self.callbacks:
            callback.on_train_end(trainer)


class EarlyStopping(Callback):
    """Stop when a monitored metric no longer improves."""

    def __init__(
        self,
        monitor: str = "val_loss",
        mode: str = "min",
        patience: int = 0,
        min_delta: float = 0.0,
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.best: float | None = None
        self.wait = 0

    def on_epoch_end(
        self, trainer: Any, epoch: int, metrics: dict[str, float],
    ) -> None:
        value = metrics.get(self.monitor)
        if value is None:
            return
        if self.best is None or self._improved(float(value)):
            self.best = float(value)
            self.wait = 0
            return
        self.wait += 1
        if self.wait > self.patience:
            trainer.should_stop = True

    def _improved(self, value: float) -> bool:
        assert self.best is not None
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta
