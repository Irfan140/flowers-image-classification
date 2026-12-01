"""Classification metrics implemented with PyTorch operations."""

from __future__ import annotations

import torch


def compute_classification_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 10,
) -> dict[str, float]:
    """Return accuracy and macro precision, recall, and F1."""
    predictions = predictions.reshape(-1).to(dtype=torch.long)
    targets = targets.reshape(-1).to(device=predictions.device, dtype=torch.long)
    if predictions.numel() != targets.numel():
        raise ValueError("predictions and targets must have the same number of items")
    if predictions.numel() == 0:
        return {name: 0.0 for name in ("accuracy", "precision", "recall", "f1")}

    encoded = targets * num_classes + predictions
    confusion = torch.bincount(encoded, minlength=num_classes**2).reshape(
        num_classes, num_classes
    ).to(dtype=torch.float64)
    true_positive = confusion.diag()
    precision = true_positive / confusion.sum(dim=0).clamp_min(1.0)
    recall = true_positive / confusion.sum(dim=1).clamp_min(1.0)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    total = confusion.sum().clamp_min(1.0)
    return {
        "accuracy": float(true_positive.sum().div(total).item()),
        "precision": float(precision.mean().item()),
        "recall": float(recall.mean().item()),
        "f1": float(f1.mean().item()),
    }


classification_metrics = compute_classification_metrics
