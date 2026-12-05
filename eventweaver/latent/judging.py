"""Fixed-noise scope for reproducible loss evaluation (used by the validation loops of the trainers)."""

from __future__ import annotations

import contextlib

import torch

__all__ = ["fixed_noise"]


@contextlib.contextmanager
def fixed_noise(seed: int):
    """Fix the global RNG within the scope and **restore** it on exit.

    The ``training_losses`` of diffusion / flow models draw ``t`` and ``x0`` from the global RNG;
    without fixing it, two consecutive forwards with the same parameters give different losses
    (measured 2.0028 vs 1.9520), so validation losses would compare noise rather than models.
    """
    state = torch.get_rng_state()
    # **randn on CUDA uses the CUDA RNG**; saving only the CPU state would leave the GPU-path noise
    # irreproducible -- the same problem this function guards against, on another device.
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)          # seeds all devices
        yield
    finally:
        torch.set_rng_state(state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
