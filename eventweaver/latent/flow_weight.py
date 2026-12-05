"""Flow-matching loss per position that also returns the sampled flow time t.

Convention: ``x_t = t*x_clean + (1-t)*eps`` => **low t = high noise**.

**Why this module exists**: the upstream ``Transport.training_losses`` returns only ``pred`` and ``loss``, reduced over
fixed dimensions and **without t** (upstream CMDM ``diffusions/transport/transport.py:165-168``); the part-latent model
needs the per-(position, part) loss to mask padding positions.
This module **reuses** ``transport.sample`` and ``transport.path_sampler.plan`` (upstream code neither copied nor changed),
so the random numbers are consumed in exactly the same order as by the upstream ``training_losses``.

The equivalence holds for the configuration used here: ``prediction="velocity"``, ``path_type="Linear"``,
``loss_weight=None`` (``create_transport`` is called with ``num_frame_per_block`` only).
"""
from __future__ import annotations

import torch

from .upstream_bridge import UPSTREAM_ROOT  # noqa: F401  # makes sure the upstream is on sys.path

__all__ = ["flow_losses_with_t"]


def flow_losses_with_t(transport, model_fn, x1: torch.Tensor,
                       model_kwargs: dict, dim=(3,)) -> tuple[torch.Tensor, torch.Tensor]:
    """Same path as the upstream ``training_losses``, but **also returns t**.

    Args:
        transport: the result of ``create_transport(...)``.
        model_fn: per-step forward (here ``BModel.forward_step``).
        x1: ``[B, T', P, D]`` clean latents.
        model_kwargs: passed through to ``model_fn``.
        dim: dimensions averaged to obtain the per-position loss; here ``(3,)`` => returns ``[B, T', P]``.

    Returns:
        ``(per_position_loss, t)``. ``t`` has shape ``[B, T']`` (constant within a block, independent across blocks).

    Random-number order as upstream: ``transport.sample`` first draws ``randn_like`` (noise), then ``rand`` (t).
    **This function does not sample by itself**, so that no second random stream is created.
    """
    from eventweaver._vendor.cmdm.diffusions.transport.utils import mean_flat

    t, x0, x1 = transport.sample(x1)
    t, xt, ut = transport.path_sampler.plan(t, x0, x1)
    out = model_fn(xt, t, **model_kwargs)
    b, *_, c = xt.shape
    if out.size() != (b, *xt.size()[1:-1], c):
        raise ValueError(f"model output shape {tuple(out.size())} does not match xt {tuple(xt.size())}")
    return mean_flat((out - ut) ** 2, dim=dim), t
