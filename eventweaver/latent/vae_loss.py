"""Training loss of the six-part VAE: reconstruction + KL.

Written from scratch instead of reusing the upstream ``ReConsLoss``: the latter has HumanML3D-specific ``root_dim=4``
indexing (``motion[..., :4]`` treated as root), meaningless for 141-D -- our root block is
``[126:141]``. The upstream ``ReConsLossWithVF`` also depends on a Part-TMR auxiliary model, which this project does not use.

Masking
--------
Sample lengths differ within a batch (the length contract pads to 4 discrete buckets), so every reduction must be **normalised by the valid amount,
not the nominal capacity**. Otherwise batches with short samples are diluted by padding and the loss scale drifts with batch composition.

* reconstruction is masked by **valid frames**: ``valid_frames[i] = L_i``
* KL is masked by **valid latents**: ``valid_latents[i] = L_i / 4`` (divisibility guaranteed by the length contract)

Parts
--------
The six VAEs have **no gradient coupling** -- each decoder writes only its own channel group and gets gradients only from it.
The loss is therefore **computed per part**: each part is normalised over its own channels, then the six are averaged with equal weights.
A global mean over the 141 channels would weight the parts by their channel counts (rot only 10.6%), without justification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

import torch
import torch.nn.functional as F

from .part_split import PART_ORDER, PartSplit

__all__ = ["VAELossConfig", "VAELossOutput", "six_part_vae_loss"]

ReconKind = Literal["l1_smooth", "l1", "l2"]

#: values of the upstream ``conf/train_ae.yaml``, a starting point rather than a conclusion.
UPSTREAM_DEFAULTS: Final[dict[str, float | str]] = {
    "recons_loss": "l1_smooth",
    "kl_weight": 0.01,
    "kl_warmup_iter": 2000,
}


@dataclass(frozen=True)
class VAELossConfig:
    """Loss hyperparameters.

    Attributes:
        recons_loss: reconstruction loss type. Defaults to the upstream ``l1_smooth``.
        kl_weight: upper bound of the KL weight. Defaults to the upstream 0.01.
        kl_warmup_iter: iterations over which the KL weight rises linearly from 0 to ``kl_weight``; 0 means no warm-up.
        free_bits: lower bound of the KL per latent dimension (nats). >0 suppresses posterior collapse; default 0 = off.
    """

    recons_loss: ReconKind = "l1_smooth"
    kl_weight: float = 0.01
    kl_warmup_iter: int = 2000
    free_bits: float = 0.0


@dataclass
class VAELossOutput:
    """Loss and per-part diagnostics.

    Attributes:
        total: scalar for backpropagation.
        recon: whole-body reconstruction term (normalised by valid frames).
        kl: whole-body KL term (normalised by valid latents).
        kl_weight_now: KL weight in effect at this step (after warm-up).
        per_part_recon: per-part reconstruction error, diagnostics only.
        per_part_kl: per-part KL, diagnostics only.
    """

    total: torch.Tensor
    recon: torch.Tensor
    kl: torch.Tensor
    kl_weight_now: float
    per_part_recon: dict[str, torch.Tensor]
    per_part_kl: dict[str, torch.Tensor]

    def scalars(self) -> dict[str, float]:
        """Convert to a float dict for logging."""
        out = {
            "loss": float(self.total),
            "recon": float(self.recon),
            "kl": float(self.kl),
            "kl_weight": self.kl_weight_now,
        }
        out.update({f"recon/{k}": float(v) for k, v in self.per_part_recon.items()})
        out.update({f"kl/{k}": float(v) for k, v in self.per_part_kl.items()})
        return out


def _time_mask(lengths: torch.Tensor, horizon: int) -> torch.Tensor:
    """Valid lengths ``[B]`` -> boolean mask ``[B, horizon]``."""
    ar = torch.arange(horizon, device=lengths.device).unsqueeze(0)
    return ar < lengths.unsqueeze(1)


def _elementwise_recon(pred: torch.Tensor, target: torch.Tensor, kind: ReconKind) -> torch.Tensor:
    if kind == "l1_smooth":
        return F.smooth_l1_loss(pred, target, reduction="none")
    if kind == "l1":
        return (pred - target).abs()
    if kind == "l2":
        return (pred - target) ** 2
    raise ValueError(f"unknown reconstruction loss type: {kind!r}")


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the positions where ``mask`` is True.

    ``x`` has shape ``[B, T, ...]``, ``mask`` ``[B, T]``. The denominator is the **number of valid elements**,
    not ``x.numel()``; an all-false mask gives 0, not NaN.
    """
    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)
    # torch.where instead of `x * mask`: multiplicative masking is right for finite values, but **inf*0 = nan**,
    # so an inf/nan at a masked position would poison the whole reduction (measured: perturbations of +-10 stay exactly 0,
    # +-50 overflow logvar.exp() and give nan). where replaces them at the source.
    m = mask.to(x.dtype)
    n_valid = m.expand_as(x).sum()
    return torch.where(mask.expand_as(x), x, torch.zeros((), dtype=x.dtype, device=x.device)).sum() \
        / n_valid.clamp_min(1.0)


def six_part_vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    valid_frames: torch.Tensor,
    part_split: PartSplit,
    cfg: VAELossConfig | None = None,
    step: int | None = None,
) -> VAELossOutput:
    """Training loss of the six-part VAE.

    Args:
        recon: reconstructed 141-D motion, ``[B, T, 141]``.
        target: ground truth, same shape.
        mu: posterior mean, ``[B, T', 6, D]``.
        logvar: posterior log-variance, same shape.
        valid_frames: valid frames per sample ``[B]``, multiples of 4 (guaranteed by the length contract).
        part_split: channel mapping, for per-part diagnostics.
        cfg: loss hyperparameters.
        step: current iteration, for the KL warm-up; ``None`` means no warm-up (full weight).

    Returns:
        :class:`VAELossOutput`.

    Raises:
        ValueError: shape mismatch, or ``valid_frames`` not a multiple of the downsampling factor.
    """
    cfg = cfg or VAELossConfig()
    if recon.shape != target.shape:
        raise ValueError(f"recon {tuple(recon.shape)} != target {tuple(target.shape)}")
    if mu.shape != logvar.shape:
        raise ValueError(f"mu {tuple(mu.shape)} != logvar {tuple(logvar.shape)}")

    b, t_frames, _ = target.shape
    t_latent = mu.shape[1]
    if t_frames % t_latent:
        raise ValueError(f"{t_frames} frames is not a multiple of {t_latent} latents")
    downsample = t_frames // t_latent

    if torch.any(valid_frames % downsample != 0):
        bad = valid_frames[valid_frames % downsample != 0][:5].tolist()
        raise ValueError(
            f"valid_frames must be multiples of {downsample}, got {bad}. "
            "The length contract (L = floor(n/4)*4) should guarantee this; the data assembly bypassed the contract."
        )
    valid_latents = valid_frames // downsample

    frame_mask = _time_mask(valid_frames, t_frames)
    latent_mask = _time_mask(valid_latents, t_latent)

    # ---- reconstruction: **per part**, then equal-weight average ----
    # the six VAEs have no gradient coupling (each decoder writes only its own channels), so a global mean over the 141
    # channels would weight the parts' gradients by their **channel counts** -- rot has only 15 channels and would drop to 10.6%,
    # although it carries the global trajectory (measured: a velocity error of 1 mm per frame integrates to 26.6 cm of drift).
    # That weighting has no justification, hence: each part normalised over its own channels, then an equal-weight average over the six.
    err = _elementwise_recon(recon, target, cfg.recons_loss)          # [B, T, 141]
    per_part_recon = {
        name: _masked_mean(chunk, frame_mask)
        for name, chunk in part_split.split(err).items()
    }
    recon_total = torch.stack([per_part_recon[n] for n in PART_ORDER]).mean()

    # ---- KL: element-wise KL(q||N(0,I)), optional free bits ----
    kl_el = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)           # [B, T', 6, D]
    if cfg.free_bits > 0:
        kl_el = kl_el.clamp_min(cfg.free_bits)
    per_part_kl = {
        name: _masked_mean(kl_el.select(-2, i), latent_mask)
        for i, name in enumerate(PART_ORDER)
    }
    # same rule as reconstruction: equal weights per part. The six D are equal, so this equals the global mean numerically,
    # but it is written as equal weights to keep the two terms consistent -- if parts ever get different D, this will not change silently.
    kl_total = torch.stack([per_part_kl[n] for n in PART_ORDER]).mean()

    if cfg.kl_warmup_iter > 0 and step is not None:
        ramp = min(1.0, max(0.0, (step + 1) / cfg.kl_warmup_iter))
    else:
        ramp = 1.0
    kl_w = cfg.kl_weight * ramp

    return VAELossOutput(
        total=recon_total + kl_w * kl_total,
        recon=recon_total,
        kl=kl_total,
        kl_weight_now=kl_w,
        per_part_recon=per_part_recon,
        per_part_kl=per_part_kl,
    )
