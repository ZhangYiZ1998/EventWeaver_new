"""Flow sampling of the part-latent generator: FSS / pyramid schedule, CFG, chunked generation.

The part-latent models (:class:`eventweaver.backbones.part_latent.model.BModel` and its +EventWeaver subclass) inherit
this class for sampling only; they define the network, ``forward_step`` and the training objective themselves.

Relation to the upstream ``models.Causal_DiT.DiT``: the three schedule-matrix helpers are **bound unchanged** from upstream
(independent of the part axis), so the FSS / pyramid schedules are verbatim the paper's original implementation. Changed:

1. the latents are ``[B, T', 6, D]``; the noise level ``[B, T']`` is broadcast over parts, never sampled per part;
2. the text condition is batch-first ``[B, Lc, C]`` (upstream is len-first), so CFG concatenates along the batch axis;
3. fixes the upstream ``generate()`` defect where ``xs_pred_input`` is unassigned when ``cond_scale == 1.0``.

A subclass must provide ``forward_step(x, t, conds, conds_mask, attention_mask, force_mask=False)``, a ``cfg`` with
``num_parts`` / ``latent_dim`` / ``num_frame_per_block``, and the attributes read by the upstream helpers and the sampler:
``sampling_timesteps``, ``uncertainty_scale``, ``scheduling_matrix_type``, ``num_frame_per_block``, ``n_tokens``,
``chunk_size``.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .upstream_bridge import UpstreamDiT, lengths_to_mask

__all__ = ["PartFlowSampling"]


class PartFlowSampling(nn.Module):
    """Sampling methods shared by the part-latent generators (no parameters of its own)."""

    _generate_scheduling_matrix = UpstreamDiT._generate_scheduling_matrix
    _generate_pyramid_scheduling_matrix = UpstreamDiT._generate_pyramid_scheduling_matrix
    _generate_trapezoid_scheduling_matrix = UpstreamDiT._generate_trapezoid_scheduling_matrix

    @contextmanager
    def _sampling_mode(self):
        """Switch to eval temporarily and restore the previous state after sampling.

        **Why this is needed**: while ``self.training`` is true, ``forward_step`` randomly zeroes the whole text condition
        with probability ``cond_mask_prob`` -- that is how the unconditional branch of CFG is trained.
        When sampling periodically inside the training loop (the model being in ``train()`` at that moment), the conditional branch would be
        silently zeroed with probability ``cond_mask_prob``, contaminating CFG **without any error**,
        showing only as "sampling quality slightly worse than expected". The upstream ``DiT.generate`` does not handle this either.

        A check hit this on its first run with ``max|d|=1.338`` (expected < 1e-5).
        """
        was_training = self.training
        self.eval()
        try:
            yield
        finally:
            if was_training:
                self.train()

    def _check_latent_len(self, t_prime: int) -> None:
        """Check block-length divisibility before the transport reshapes, replacing the cryptic upstream error.

        **Training path only** (``forward_loss``). The generation path does not need divisibility; see the comment in ``forward_step``.
        """
        if t_prime % self.cfg.num_frame_per_block:
            raise ValueError(
                f"T'={t_prime} is not a multiple of num_frame_per_block={self.cfg.num_frame_per_block}. "
                "The length contract only produces multiples of it; another value means the batch assembly bypassed length_contract.yaml."
            )

    # ------------------------------------------------------------------ sampling
    def forward_with_CFG(
        self, x, t, conds, conds_mask, attention_mask, cfg: float = 1.0
    ) -> torch.Tensor:
        """Same structure as upstream; with ``cfg == 1.0`` no batch duplication."""
        if cfg != 1.0:
            half = x[: len(x) // 2]
            x = torch.cat([half, half], dim=0)
        out = self.forward_step(x, t, conds, conds_mask, attention_mask)
        if cfg != 1.0:
            cond_eps, uncond_eps = torch.split(out, len(out) // 2, dim=0)
            half_eps = uncond_eps + cfg * (cond_eps - uncond_eps)
            out = torch.cat([half_eps, half_eps], dim=0)
        return out

    def sample(
        self, x, cond_vector, conds_mask, padding_mask,
        from_noise_levels, to_noise_levels, cfg: float = 3.0,
        prefix_latents=None,
    ) -> torch.Tensor:
        """Single FSS update. The noise level ``[B,T']`` is broadcast to ``[B,T',1,1]``; **never sampled independently per part**."""
        from einops import rearrange

        from_noise_levels = rearrange(from_noise_levels, "len batch -> batch len")
        to_noise_levels = rearrange(to_noise_levels, "len batch -> batch len")
        pred_v = self.forward_with_CFG(
            x, from_noise_levels, cond_vector, conds_mask, padding_mask, cfg=cfg
        )
        if prefix_latents is None:
            delta = (to_noise_levels - from_noise_levels)[..., None, None]
            return x + delta * pred_v
        pred_x0 = x + (1 - from_noise_levels)[..., None, None] * pred_v
        pred_x0[:, : prefix_latents.shape[1]] = prefix_latents
        new_noise = torch.randn_like(pred_x0)
        return (
            pred_x0 * to_noise_levels[..., None, None]
            + new_noise * (1 - to_noise_levels)[..., None, None]
        )

    @torch.no_grad()
    def generate(
        self,
        conds: torch.Tensor,
        conds_mask: torch.Tensor,
        latent_lens: torch.Tensor | Sequence[int],
        cond_scale: float = 1.0,
        prefix_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """FSS / pyramid sampling, output ``[B, T', P, D]``.

        Args:
            conds / conds_mask: ``[B, Lc, text_dim]`` / ``[B, Lc]``.
            latent_lens: ``[B]`` latents to generate per sample (**not frames**).
            cond_scale: CFG strength; ``1.0`` means no CFG (upstream has a defect on this path, fixed here).
            prefix_latents: ``[B, T_prefix, P, D]`` prefix for continuation.
        """
        with self._sampling_mode():
            return self._generate_impl(conds, conds_mask, latent_lens, cond_scale, prefix_latents)

    def _generate_impl(self, conds, conds_mask, latent_lens, cond_scale, prefix_latents) -> torch.Tensor:
        """Implementation of :meth:`generate`. **The caller must already be in eval**, see :meth:`_sampling_mode`."""
        device = next(self.parameters()).device
        p, d = self.cfg.num_parts, self.cfg.latent_dim
        if not torch.is_tensor(latent_lens):
            latent_lens = torch.tensor(list(latent_lens))
        latent_lens = latent_lens.to(device=device, dtype=torch.long)

        b = int(latent_lens.numel())
        l = int(latent_lens.max().item())
        non_pad_mask = lengths_to_mask(latent_lens, l)
        n_prefix = prefix_latents.shape[1] if prefix_latents is not None else 0
        if n_prefix:
            non_pad_mask = torch.cat(
                [torch.ones((b, n_prefix), device=device, dtype=torch.bool), non_pad_mask], dim=1
            )

        use_cfg = cond_scale != 1.0
        if use_cfg:
            # batch-first: the unconditional branch is concatenated along the **batch axis** (upstream is len-first, hence dim=1)
            conds = torch.cat([conds, torch.zeros_like(conds)], dim=0)
            conds_mask = torch.cat([conds_mask, conds_mask], dim=0)
            non_pad_mask = torch.cat([non_pad_mask, non_pad_mask], dim=0)
            if prefix_latents is not None:
                prefix_latents = torch.cat([prefix_latents, prefix_latents], dim=0)

        xs_pred = torch.zeros((b, 0, p, d), device=device)
        curr, n_total = 0, l + n_prefix
        while curr < n_total:
            horizon = min(n_total - curr, self.chunk_size) if self.chunk_size > 0 else n_total - curr
            if horizon > self.n_tokens:
                raise ValueError(
                    f"horizon={horizon} exceeds n_tokens={self.n_tokens}. "
                    "For long sequences set chunk_size (<= n_tokens) to generate in chunks."
                )
            n_block = -(-horizon // self.num_frame_per_block)
            sm = self._generate_scheduling_matrix(n_block)
            sm = sm.repeat(self.num_frame_per_block, axis=1)[:, :horizon]
            sm = 1 - sm / self.sampling_timesteps

            xs_pred = torch.cat([xs_pred, torch.randn((b, horizon, p, d), device=device)], dim=1)
            start = max(0, curr + horizon - self.n_tokens)

            for m in range(sm.shape[0] - 1):
                zeros = np.zeros((curr,), dtype=np.int64)
                f_lv = torch.from_numpy(
                    np.concatenate((zeros, sm[m]))[:, None].repeat(b, axis=1)
                ).to(device).float()
                t_lv = torch.from_numpy(
                    np.concatenate((zeros, sm[m + 1]))[:, None].repeat(b, axis=1)
                ).to(device).float()

                if use_cfg:
                    model_in = torch.cat([xs_pred, xs_pred], dim=0)
                    f_lv = torch.cat([f_lv, f_lv], dim=1)
                    t_lv = torch.cat([t_lv, t_lv], dim=1)
                else:
                    # upstream misses this assignment; with cond_scale==1.0 it raises UnboundLocalError
                    # (covered by a regression check).
                    model_in = xs_pred

                gen = self.sample(
                    model_in[:, start:],
                    cond_vector=conds, conds_mask=conds_mask,
                    padding_mask=non_pad_mask[:, start : curr + horizon],
                    from_noise_levels=f_lv[start:], to_noise_levels=t_lv[start:],
                    cfg=cond_scale, prefix_latents=prefix_latents,
                )
                if use_cfg:
                    gen = gen.chunk(2, dim=0)[0]
                xs_pred[:, start:] = gen
            curr += horizon

        return xs_pred[:, n_prefix:]
