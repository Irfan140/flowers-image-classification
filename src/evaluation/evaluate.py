"""Evaluate a classifier and summarize its test metrics."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

from src.utils.distributed import reduce_sum


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: Iterable[Any],
    device: torch.device | str,
    criterion: nn.Module | None = None,
) -> dict[str, float]:
    """Evaluate on a loader and reduce metric counts across DDP workers."""
    selected_device = torch.device(device)
    model.eval()
    class_count = int(getattr(getattr(model, "module", model), "num_classes", 10))
    # Keep a confusion matrix so macro metrics are exact across all batches.
    confusion = torch.zeros(
        class_count, class_count, dtype=torch.float64, device=selected_device
    )
    loss_sum = torch.zeros((), dtype=torch.float64, device=selected_device)
    sample_count = torch.zeros((), dtype=torch.float64, device=selected_device)

    for images, targets in dataloader:
        images = images.to(selected_device, non_blocking=True)
        targets = targets.to(selected_device, non_blocking=True)
        logits = model(images)
        predictions = logits.argmax(dim=1)
        encoded = targets.to(torch.long) * class_count + predictions.to(torch.long)
        confusion += torch.bincount(
            encoded, minlength=class_count**2
        ).reshape(class_count, class_count)
        batch_size = targets.size(0)
        if criterion is not None:
            loss_sum += criterion(logits, targets).to(torch.float64) * batch_size
        sample_count += batch_size

    confusion = reduce_sum(confusion)
    loss_sum = reduce_sum(loss_sum)
    sample_count = reduce_sum(sample_count)
    true_positive = confusion.diag()
    precision = true_positive / confusion.sum(dim=0).clamp_min(1.0)
    recall = true_positive / confusion.sum(dim=1).clamp_min(1.0)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    total = confusion.sum().clamp_min(1.0)
    metrics = {
        "accuracy": float((true_positive.sum() / total).item()),
        "precision": float(precision.mean().item()),
        "recall": float(recall.mean().item()),
        "f1": float(f1.mean().item()),
    }
    if criterion is not None:
        metrics["loss"] = float((loss_sum / sample_count.clamp_min(1.0)).item())
    return metrics
