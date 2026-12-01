"""Utilities for single-process and DistributedDataParallel training."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


@dataclass(frozen=True)
class DistributedState:
    """Runtime information for the current process."""

    enabled: bool
    rank: int
    local_rank: int
    world_size: int


def is_distributed() -> bool:
    """Return whether a process group is active."""
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """Return the global process rank."""
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    """Return the number of participating processes."""
    return dist.get_world_size() if is_distributed() else 1


def is_main_process() -> bool:
    """Return whether this is rank zero."""
    return get_rank() == 0


def setup_distributed() -> DistributedState:
    """Initialize DDP when launched through torchrun."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and not is_distributed():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method="env://")

    return DistributedState(
        enabled=is_distributed(),
        rank=get_rank(),
        local_rank=local_rank,
        world_size=get_world_size(),
    )


def cleanup_distributed() -> None:
    """Close the active process group."""
    if is_distributed():
        dist.destroy_process_group()


def barrier() -> None:
    """Synchronize all ranks when DDP is active."""
    if is_distributed():
        dist.barrier()


def wrap_distributed(
    model: torch.nn.Module,
    device: torch.device,
    state: DistributedState | None = None,
) -> torch.nn.Module:
    """Wrap a model in DDP only for a multi-process run."""
    state = state or DistributedState(
        enabled=is_distributed(),
        rank=get_rank(),
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        world_size=get_world_size(),
    )
    if not state.enabled:
        return model
    if device.type == "cuda":
        return DistributedDataParallel(
            model,
            device_ids=[state.local_rank],
            output_device=state.local_rank,
        )
    return DistributedDataParallel(model)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module when model is DDP-wrapped."""
    return model.module if isinstance(model, DistributedDataParallel) else model


def reduce_sum(value: torch.Tensor) -> torch.Tensor:
    """Sum a tensor across ranks and return the reduced tensor."""
    result = value.detach().clone()
    if is_distributed():
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result


def reduce_metrics(
    metrics: Mapping[str, float], device: torch.device | str,
) -> dict[str, float]:
    """Average scalar metrics across ranks."""
    if not metrics:
        return {}
    values = torch.tensor(list(metrics.values()), dtype=torch.float64, device=device)
    if is_distributed():
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        values /= get_world_size()
    return {name: float(value) for name, value in zip(metrics, values.tolist())}
