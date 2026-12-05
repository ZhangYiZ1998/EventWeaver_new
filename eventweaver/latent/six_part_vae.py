"""SixPartCausalVAE -- the 141-D front end made of six independent causal VAEs.

Structure::

    141-D motion --split--> 6 part tensors --6 independent causal VAEs--> Z [B, T/4, 6, D]

The six VAEs have fully independent parameters but share one topology (two stride-2 levels, T -> T/4) and one latent
width ``D``, so that the part axis of the downstream DiT is clean. Encoders and decoders reuse the upstream implementation, see
:mod:`eventweaver.latent.upstream_bridge`.

**Deliberately not done**: no Part-TMR, no VF / semantic alignment loss, no reuse of the upstream
``root_dim=4`` HumanML3D indexing (see :mod:`eventweaver.latent.vae_loss`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn

from .part_split import PART_ORDER, PartSplit, load_part_split
from .seeding import make_generator
from .upstream_bridge import CausalDecoder, CausalEncoder

__all__ = ["SixPartCausalVAE", "SixPartVAEConfig", "SixPartVAEOutput"]

#: clamp interval of the upstream logvar. ``CausalEncoder`` defaults to an empty list, which raises IndexError if not passed.
_LOGVAR_CLIP: tuple[int, int] = (-30, 20)


@dataclass(frozen=True)
class SixPartVAEConfig:
    """Hyperparameters of the six-part VAE.

    Attributes:
        latent_dim: latent width ``D`` per part, 32.
        width: internal channel width of encoder / decoder. The upstream whole-body VAE uses 1024; copying that for six independent networks
            would blow up the parameter count, and each part has only 15-30 input dimensions, so the default is smaller.
            It was set from reconstruction diagnostics before the real training.
        hidden_size: intermediate width of encoder output / decoder input, usually equal to ``width``.
        depth: Resnet depth per level.
        down_t: number of downsampling levels. **Frozen at 2**; together with ``stride_t=2`` gives T -> T/4.
        stride_t: stride per level. **Frozen at 2**.
        dilation_growth_rate: dilation growth rate of the upstream Resnet.
        posterior_sample: whether to sample with reparameterisation. ``True`` in training; ``False``
            only in diagnostics that need deterministic latents, and must be recorded explicitly.
    """

    latent_dim: int = 32
    width: int = 256
    hidden_size: int = 256
    depth: int = 3
    down_t: int = 2
    stride_t: int = 2
    dilation_growth_rate: int = 3
    posterior_sample: bool = True

    @property
    def downsample(self) -> int:
        """Temporal downsampling factor, ``stride_t ** down_t``."""
        return self.stride_t**self.down_t

    def __post_init__(self) -> None:
        if self.downsample != 4:
            raise ValueError(
                f"the length contract fixes T -> T/4, but stride_t={self.stride_t}, "
                f"down_t={self.down_t} give T/{self.downsample}. "
                "Changing it changes the data contract (eventweaver/latent/configs/length_contract*.yaml)."
            )


@dataclass
class SixPartVAEOutput:
    """Return value of :meth:`SixPartCausalVAE.forward`.

    Attributes:
        recon: reconstructed 141-D motion, ``[B, T, 141]``.
        z: sampled latents, ``[B, T', 6, D]``, part axis in :data:`PART_ORDER`.
        mu: posterior mean, same shape as ``z``.
        logvar: posterior log-variance, same shape as ``z``.
    """

    recon: torch.Tensor
    z: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor


class _PartVAE(nn.Module):
    """Causal VAE of one part. Encoder and decoder come from upstream; only the wiring is done here."""

    def __init__(self, in_dim: int, cfg: SixPartVAEConfig) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.encoder = CausalEncoder(
            input_emb_width=in_dim,
            hidden_size=cfg.hidden_size,
            down_t=cfg.down_t,
            stride_t=cfg.stride_t,
            width=cfg.width,
            depth=cfg.depth,
            dilation_growth_rate=cfg.dilation_growth_rate,
            latent_dim=cfg.latent_dim,
            clip_range=list(_LOGVAR_CLIP),
        )
        self.decode_proj = nn.Linear(cfg.latent_dim, cfg.hidden_size)
        self.decoder = CausalDecoder(
            input_emb_width=in_dim,
            hidden_size=cfg.hidden_size,
            down_t=cfg.down_t,
            stride_t=cfg.stride_t,
            width=cfg.width,
            depth=cfg.depth,
            dilation_growth_rate=cfg.dilation_growth_rate,
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``[B, T, in_dim]`` -> ``(mu, logvar)``, each ``[B, T', latent_dim]``.

        Only ``mu`` and ``logvar`` are taken: the upstream ``CausalEncoder.forward`` always samples once internally
        (**even in eval**), with the global RNG, which cannot be controlled.
        Here sampling is done outside with derived seeds, so the ``z`` returned by upstream is discarded.
        """
        _, mu, logvar = self.encoder(x.transpose(1, 2))
        return mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """``[B, T', latent_dim]`` -> ``[B, T, in_dim]``."""
        return self.decoder(self.decode_proj(z)).transpose(1, 2)


class SixPartCausalVAE(nn.Module):
    """Causal VAE between 141-D motion and six latent streams.

    Args:
        cfg: hyperparameters. Defaults in :class:`SixPartVAEConfig`.
        part_split: channel mapping; defaults to the frozen ``part_split_6.yaml``.

    Example:
        >>> vae = SixPartCausalVAE()
        >>> x = torch.randn(2, 48, 141)
        >>> out = vae(x)
        >>> out.z.shape, out.recon.shape
        (torch.Size([2, 12, 6, 32]), torch.Size([2, 48, 141]))
    """

    def __init__(
        self,
        cfg: SixPartVAEConfig | None = None,
        part_split: PartSplit | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or SixPartVAEConfig()
        self.part_split = part_split or load_part_split()
        # ModuleDict keyed by stable part names, independent of implicit integer order
        self.parts = nn.ModuleDict(
            {name: _PartVAE(self.part_split.part_dims[name], self.cfg) for name in PART_ORDER}
        )

    # ------------------------------------------------------------------ properties
    @property
    def latent_dim(self) -> int:
        return self.cfg.latent_dim

    @property
    def downsample(self) -> int:
        return self.cfg.downsample

    def parameter_counts(self) -> dict[str, int]:
        """Parameter counts per part and in total, for capacity reports."""
        counts = {n: sum(p.numel() for p in self.parts[n].parameters()) for n in PART_ORDER}
        counts["total"] = sum(counts.values())
        return counts

    # ------------------------------------------------------------------ forward
    def _reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        generators: Sequence[torch.Generator] | None,
    ) -> torch.Tensor:
        """Sample with derived seeds; falls back to the global RNG when ``generators`` is ``None``.

        One generator per sample, so that "the same ``(global_seed, sample_id, epoch)``
        gives the same latent" holds even when the batch composition changes -- with one generator per batch,
        a sample's position in the batch would affect its noise and reproducibility would break.
        """
        if not self.cfg.posterior_sample:
            return mu
        std = torch.exp(0.5 * logvar)
        if generators is None:
            return mu + std * torch.randn_like(std)
        if len(generators) != mu.shape[0]:
            raise ValueError(f"{len(generators)} generators != batch {mu.shape[0]}")
        # **noise is always generated on CPU and then moved to the target device.**
        # two reasons:
        #   1) `torch.randn(..., generator=g, device='cuda')` requires g to be a CUDA generator,
        #      while `make_generator` creates CPU generators -- using them directly raises
        #      "Expected a 'cuda' device type for generator but found 'cpu'".
        #      (Measured: a VAE smoke-tested only on CPU crashed at the first GPU step.)
        #   2) more importantly, **reproducibility across devices**: CUDA's Philox and CPU's MT19937 give
        #      different numbers for the same seed. With per-device generators, the contract "the same (seed, sample_id, epoch)
        #      gives the same latent" would not hold between CPU and GPU.
        # The cost is negligible: 2.4 MB of host-to-device copy per step at B=64, T'=48.
        eps = torch.stack(
            [torch.randn(mu.shape[1:], generator=g, dtype=mu.dtype) for g in generators]
        ).to(device=mu.device, non_blocking=True)
        return mu + std * eps

    def encode(
        self, x: torch.Tensor, generators: Sequence[torch.Generator] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``[B, T, 141]`` -> ``(z, mu, logvar)``, each ``[B, T', 6, D]``.

        Args:
            x: 141-D motion; ``T`` must be divisible by :attr:`downsample` (guaranteed by the length contract).
            generators: one ``torch.Generator`` per sample; ``None`` uses the global RNG.

        Raises:
            ValueError: invalid shape of ``x``, or the six parts give different latent lengths.
        """
        if x.ndim != 3 or x.shape[-1] != self.part_split.total_dim:
            raise ValueError(f"expected [B, T, {self.part_split.total_dim}], got {tuple(x.shape)}")
        if x.shape[1] % self.downsample:
            raise ValueError(
                f"T={x.shape[1]} is not divisible by {self.downsample}. "
                "The length contract (length-contract-v1) requires valid lengths to be multiples of 4; "
                "the upstream encoder floors, so a non-divisible length would silently drop trailing frames."
            )

        parts = self.part_split.split(x)
        mus, logvars = {}, {}
        for name in PART_ORDER:
            mus[name], logvars[name] = self.parts[name].encode(parts[name])

        lengths = {name: mus[name].shape[1] for name in PART_ORDER}
        if len(set(lengths.values())) != 1:
            raise RuntimeError(f"the six parts give different latent lengths: {lengths}")

        mu = self.part_split.stack(mus)
        logvar = self.part_split.stack(logvars)
        return self._reparameterize(mu, logvar, generators), mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """``[B, T', 6, D]`` -> ``[B, T, 141]``."""
        if z.ndim != 4 or z.shape[-2] != len(PART_ORDER):
            raise ValueError(f"expected [B, T', {len(PART_ORDER)}, D], got {tuple(z.shape)}")
        zs = self.part_split.unstack(z)
        recon = {name: self.parts[name].decode(zs[name]) for name in PART_ORDER}
        return self.part_split.join(recon)

    def forward(
        self, x: torch.Tensor, generators: Sequence[torch.Generator] | None = None
    ) -> SixPartVAEOutput:
        """Encode and decode right away; returns reconstruction and posterior statistics."""
        z, mu, logvar = self.encode(x, generators)
        return SixPartVAEOutput(recon=self.decode(z), z=z, mu=mu, logvar=logvar)

    # ------------------------------------------------------------------ convenience
    def make_generators(
        self, global_seed: int, sample_ids: Sequence[str], epoch: int
    ) -> list[torch.Generator]:
        """Derive per-sample generators for a batch."""
        return [make_generator(global_seed, sid, epoch) for sid in sample_ids]
