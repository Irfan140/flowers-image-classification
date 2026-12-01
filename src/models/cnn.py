"""Compact CNN for class-folder image classification datasets."""

from __future__ import annotations

from typing import Any, Mapping

from torch import nn


class ImageClassificationCNN(nn.Module):
    """Three convolutional blocks followed by a small classifier."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        channels: tuple[int, ...] = (32, 64, 128),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if len(channels) not in {2, 3}:
            raise ValueError("channels must describe two or three convolution blocks")
        self.num_classes = num_classes
        blocks: list[nn.Module] = []
        current_channels = in_channels
        for out_channels in channels:
            blocks.extend(
                [
                    nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                    nn.Dropout2d(p=dropout),
                ]
            )
            current_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(current_channels, num_classes),
        )

    def forward(self, images):
        """Return class logits for a batch of images."""
        features = self.features(images)
        return self.classifier(self.pool(features))


def build_model(config: Mapping[str, Any] | None = None) -> ImageClassificationCNN:
    """Build the CNN using dimensions discovered from the dataset."""
    values = dict(config or {})
    return ImageClassificationCNN(
        in_channels=int(values.get("in_channels", 3)),
        num_classes=int(values.get("num_classes", 10)),
        channels=tuple(int(value) for value in values.get("channels", [32, 64, 128])),
        dropout=float(values.get("dropout", 0.25)),
    )
