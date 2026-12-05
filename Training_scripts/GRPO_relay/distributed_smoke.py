#!/usr/bin/env python3
"""Fast two-GPU collective check before starting a long GRPO run."""

from __future__ import annotations

import torch
import torch.distributed as dist

from distributed_utils import gather_objects, initialize, sum_gradients, sum_int


def main() -> None:
    rank, world_size = initialize()
    if world_size != 2:
        raise RuntimeError(f"Expected exactly two torchrun workers, got {world_size}")
    device = torch.device("cuda", torch.cuda.current_device())
    shared = torch.nn.Parameter(torch.tensor([1.0], device=device))
    sparse = torch.nn.Parameter(torch.tensor([1.0], device=device))
    shared.grad = torch.tensor([float(rank + 1)], device=device)
    if rank == 0:
        sparse.grad = torch.tensor([4.0], device=device)
    sum_gradients([shared, sparse], world_size)
    assert float(shared.grad) == 3.0
    assert float(sparse.grad) == 4.0
    assert sum_int(rank + 1, device, world_size) == 3
    assert gather_objects(rank, world_size) == [0, 1]
    if rank == 0:
        print("Distributed two-GPU NCCL gradient smoke check passed", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
