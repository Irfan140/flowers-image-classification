"""Image DataLoaders with optional PyTorch DDP sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .dataset import DatasetSplits, get_image_datasets


@dataclass(frozen=True)
class ImageDataLoaders:
    """Train, validation, and test loaders with class metadata."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader
    train_sampler: DistributedSampler | None
    class_names: tuple[str, ...]
    in_channels: int

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


def _distributed_context() -> tuple[bool, int, int]:
    """Read DDP state without requiring distributed initialization."""
    enabled = dist.is_available() and dist.is_initialized()
    if not enabled:
        return False, 0, 1
    return True, dist.get_rank(), dist.get_world_size()


def create_dataloaders(
    data_config: Mapping[str, Any],
    batch_size: int,
    num_workers: int | None = None,
    pin_memory: bool | None = None,
    distributed: bool | None = None,
    rank: int | None = None,
    world_size: int | None = None,
    seed: int = 42,
) -> ImageDataLoaders:
    """Load the configured Kaggle dataset and build all DataLoaders."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    splits: DatasetSplits = get_image_datasets(data_config, seed=seed)
    active_ddp, current_rank, current_world_size = _distributed_context()
    use_distributed = active_ddp if distributed is None else distributed
    if use_distributed:
        rank = current_rank if rank is None else rank
        world_size = current_world_size if world_size is None else world_size
        if world_size < 1 or rank < 0 or rank >= world_size:
            raise ValueError("rank must be in the range [0, world_size)")

    worker_count = int(data_config.get("num_workers", 4)) if num_workers is None else num_workers
    if worker_count < 0:
        raise ValueError("num_workers cannot be negative")
    selected_pin_memory = (
        bool(data_config.get("pin_memory", torch.cuda.is_available()))
        if pin_memory is None
        else pin_memory
    )
    train_sampler = None
    validation_sampler = None
    test_sampler = None
    if use_distributed:
        train_sampler = DistributedSampler(
            splits.train,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        validation_sampler = DistributedSampler(
            splits.validation,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )
        test_sampler = DistributedSampler(
            splits.test,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )

    loader_options: dict[str, Any] = {
        "num_workers": worker_count,
        "pin_memory": selected_pin_memory,
    }
    if worker_count > 0:
        loader_options["persistent_workers"] = True

    return ImageDataLoaders(
        train=DataLoader(
            splits.train,
            batch_size=batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            drop_last=False,
            **loader_options,
        ),
        validation=DataLoader(
            splits.validation,
            batch_size=batch_size,
            shuffle=False,
            sampler=validation_sampler,
            drop_last=False,
            **loader_options,
        ),
        test=DataLoader(
            splits.test,
            batch_size=batch_size,
            shuffle=False,
            sampler=test_sampler,
            drop_last=False,
            **loader_options,
        ),
        train_sampler=train_sampler,
        class_names=splits.class_names,
        in_channels=splits.in_channels,
    )


get_dataloaders = create_dataloaders
