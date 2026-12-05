"""Seed derivation of the VAE training data.

Policy ``seeded_posterior_sample``: **fixed seed, sample every time**. No posterior mean, no latent cache.

One derived seed drives both random draws of a sample in an epoch: the random crop start and the epsilon of the VAE
posterior. This gives true sampling (regularisation kept), variation across epochs, exact reproducibility (a resumed
epoch gives the same result) and zero storage -- consistent with not pre-generating a 141-D feature library.
"""

from __future__ import annotations

import hashlib
from typing import Final

import torch

#: domain separator of the derivation, so that it cannot collide with other hashes of the project.
_DOMAIN: Final[bytes] = b"romo-cmdm/seeded_posterior_sample/v1"

#: upper bound of the seeds torch.Generator accepts.
_SEED_MOD: Final[int] = 2**63


def derive_seed(global_seed: int, sample_id: str, epoch: int) -> int:
    """Deterministically derive a seed from ``(global_seed, sample_id, epoch)``.

    Uses BLAKE2b, not the built-in ``hash()``: the latter salts ``str`` per process
    (``PYTHONHASHSEED``) and is not reproducible across processes, which is exactly what this policy must avoid.

    Args:
        global_seed: global seed of the run, stored in the checkpoint.
        sample_id: sample identifier (``sample_id`` of the motion store).
        epoch: current epoch index, from 0.

    Returns:
        an integer in ``[0, 2**63)``.
    """
    h = hashlib.blake2b(_DOMAIN, digest_size=8)
    h.update(str(int(global_seed)).encode())
    h.update(b"\x00")
    h.update(sample_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(str(int(epoch)).encode())
    return int.from_bytes(h.digest(), "big") % _SEED_MOD


def make_generator(
    global_seed: int, sample_id: str, epoch: int, device: torch.device | str = "cpu"
) -> torch.Generator:
    """A ``torch.Generator`` seeded with :func:`derive_seed`."""
    g = torch.Generator(device=device)
    g.manual_seed(derive_seed(global_seed, sample_id, epoch))
    return g
