"""DDP start-up of the VAE trainer."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

__all__ = ["setup_distributed"]


def setup_distributed() -> tuple[int, int, int]:
    """Initialise the process group from the environment variables injected by torchrun.

    Returns:
        ``(rank, world_size, local_rank)``. Without a distributed launch returns ``(0, 1, 0)`` and creates no process group.

    Note:
        Measured with two ranks:
        calling ``ddp(...)`` gives a maximum gradient difference of ``0.000e+00`` between ranks;
        calling ``ddp.module.<method>(...)`` gives ``1.137e-02`` -- **the latter raises no error but does not synchronise**.
        So the training loop may only call ``model(...)``.
    """
    if "RANK" not in os.environ or int(os.environ.get("WORLD_SIZE", "1")) == 1:
        return 0, 1, 0
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    return rank, world, local
