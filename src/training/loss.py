"""Classification loss construction."""

from __future__ import annotations

from typing import Any

from torch import nn


def build_loss(name: str = "cross_entropy", **kwargs: Any) -> nn.Module:
    """Build the requested image-classification loss."""
    normalized = name.lower().replace("-", "_")
    if normalized in {"cross_entropy", "crossentropyloss", "ce"}:
        return nn.CrossEntropyLoss(**kwargs)
    raise ValueError(f"Unsupported loss: {name}")
