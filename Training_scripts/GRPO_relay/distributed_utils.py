"""Small torchrun helpers for one model replica and one optimizer per GPU."""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def initialize() -> tuple[int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        return 0, 1
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed GRPO requires CUDA on every worker")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    timeout_minutes = int(os.environ.get("GRPO_DISTRIBUTED_TIMEOUT_MINUTES", "10"))
    if timeout_minutes < 1:
        raise ValueError("GRPO_DISTRIBUTED_TIMEOUT_MINUTES must be positive")
    dist.init_process_group(
        backend="nccl", init_method="env://",
        timeout=timedelta(minutes=timeout_minutes),
    )
    return dist.get_rank(), dist.get_world_size()


def sum_int(value: int, device: torch.device, world_size: int) -> int:
    if world_size == 1:
        return value
    counter = torch.tensor(value, device=device, dtype=torch.int64)
    dist.all_reduce(counter, op=dist.ReduceOp.SUM)
    return int(counter.item())


def gather_objects(value, world_size: int):
    if world_size == 1:
        return [value]
    gathered = [None] * world_size
    dist.all_gather_object(gathered, value)
    return gathered


def sum_gradients(parameters, world_size: int) -> None:
    """Sum gradients from disjoint question shards before each optimizer step.

    The loss is already divided by the global trajectory count, so summing
    gradients preserves the single GPU GRPO objective.  A missing local
    gradient contributes zero but receives the global gradient if used by
    another worker.
    """
    if world_size == 1:
        return
    parameters = list(parameters)
    present = torch.tensor(
        [int(parameter.grad is not None) for parameter in parameters],
        device=parameters[0].device, dtype=torch.int32,
    )
    dist.all_reduce(present, op=dist.ReduceOp.SUM)
    present_counts = present.cpu().tolist()
    # One collective per dtype instead of two collectives per LoRA tensor.
    for dtype in sorted({parameter.dtype for parameter in parameters}, key=str):
        indices = [index for index, parameter in enumerate(parameters)
                   if parameter.dtype == dtype and present_counts[index] > 0]
        if not indices:
            continue
        local = torch.cat([
            (parameters[index].grad if parameters[index].grad is not None
             else torch.zeros_like(parameters[index])).reshape(-1)
            for index in indices
        ])
        dist.all_reduce(local, op=dist.ReduceOp.SUM)
        offset = 0
        for index in indices:
            parameter = parameters[index]
            length = parameter.numel()
            value = local[offset:offset + length].view_as(parameter)
            if parameter.grad is None:
                parameter.grad = value.clone()
            else:
                parameter.grad.copy_(value)
            offset += length
