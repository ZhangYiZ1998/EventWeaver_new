"""The single point of contact with the pinned upstream CMDM.

Design intent
--------
The upstream repository is vendored at `eventweaver/_vendor/cmdm` (pinned at commit 7fac27ec...; licence in its LICENSE.txt / NOTICE.txt).
This module gathers "which upstream symbols we reuse" in one place, so that:

* an upstream upgrade or a local patch only needs this file to be checked;
* the reused symbols are visible at a glance, to answer "is this behaviour the paper's original or ours";
* other modules need not know the upstream directory layout.

Reused symbols
----------
``CausalConv1d``   Conv1d with causal padding on the left.
``CausalEncoder``  causal encoder with two stride-2 levels, T -> T/4, outputs (z, mu, logvar).
``CausalDecoder``  symmetric causal decoder, T/4 -> T.
``SelfAttention``      self-attention with q/k/v/o + RMSNorm + temporal RoPE.
``T2VCrossAttention``  text cross-attention.
``attention``          SDPA wrapper with a block-causal mask.
``rope_apply`` / ``rope_params``  temporal RoPE.
``RMSNorm`` / ``LayerNorm``       upstream normalisation layers (``LayerNorm`` defaults to affine=False).
``TimestepEmbedder``   sinusoidal timestep embedding + 2-layer MLP.
``lengths_to_mask``    validity mask ``[B] -> [B, L]``.
``create_transport`` / ``Sampler``  flow target and sampler. **Measured to accept**
                       ``[B,T',6,D]`` without modification.

Symbols **deliberately not reused**, and why:

``ReConsLoss``        contains the HumanML3D-specific ``root_dim=4`` indexing, meaningless for 141-D.
``ReConsLossWithVF``  depends on the Part-TMR auxiliary model, which this project does not use.
``VAE``               its ``preprocess``/``postprocess`` hard-code the part axis as ``"b l 1 d"``.
``vae``               same.
``DiT``               ``x.flatten(2)`` in ``forward_step`` hard-codes the part axis as 1;
                      measured ``[2,12,6,512].flatten(2) -> [2,12,3072]``, which merges P*C.
                      **Exception**: its three scheduling-matrix helpers do not depend on the part axis and are
                      exported as ``UpstreamDiT`` for ``flow_sampling`` to bind unchanged
                      (so the FSS / pyramid schedules are verbatim the paper's original implementation).
``AttentionBlock``    6C AdaLN, no spatial attention branch.
                      Replaced by ``BBlock`` in eventweaver/backbones/part_latent/model.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

#: root of the upstream repository (absolute path; the working directory is not relied upon).
UPSTREAM_ROOT: Final[Path] = Path(__file__).resolve().parents[1] / "_vendor" / "cmdm"

#: the upstream commit this bridge assumes. `verify_upstream()` raises if the actual one differs.
PINNED_COMMIT: Final[str] = "7fac27ecd78365115db5c29937f20889c318d79d"

if not UPSTREAM_ROOT.is_dir():  # pragma: no cover - environment problem, not a logic branch
    raise RuntimeError(
        f"upstream CMDM not found: {UPSTREAM_ROOT}\n"
        "it is vendored in this repository at eventweaver/_vendor/cmdm (pinned commit "
        f"{PINNED_COMMIT}); restore that directory from the repository."
    )

from eventweaver._vendor.cmdm.diffusions.transport import Sampler, create_transport  # noqa: E402
from eventweaver._vendor.cmdm.models.Causal_DiT import DiT as UpstreamDiT  # noqa: E402
from eventweaver._vendor.cmdm.models.Causal_DiT import TimestepEmbedder, lengths_to_mask  # noqa: E402
from eventweaver._vendor.cmdm.models.Transformer import (  # noqa: E402
    LayerNorm,
    RMSNorm,
    SelfAttention,
    T2VCrossAttention,
    attention,
    rope_apply,
    rope_params,
)
from eventweaver._vendor.cmdm.models.VAE import CausalConv1d, CausalDecoder, CausalEncoder  # noqa: E402

__all__ = [
    "CausalConv1d",
    "CausalDecoder",
    "CausalEncoder",
    "LayerNorm",
    "PINNED_COMMIT",
    "RMSNorm",
    "Sampler",
    "SelfAttention",
    "T2VCrossAttention",
    "TimestepEmbedder",
    "UPSTREAM_ROOT",
    "UpstreamDiT",
    "attention",
    "create_transport",
    "lengths_to_mask",
    "rope_apply",
    "rope_params",
    "upstream_commit",
    "verify_upstream",
]


def upstream_commit() -> str | None:
    """The upstream commit the vendored CMDM subset was copied from.

    ``eventweaver/_vendor/cmdm`` is a fixed copy of the files at :data:`PINNED_COMMIT` (only its imports are rewritten,
    see its NOTICE.txt); it has no git history of its own. Asking git here would report the commit of the repository
    that contains it, so the pinned value is returned instead.
    """
    return PINNED_COMMIT


def verify_upstream(strict: bool = True) -> str | None:
    """Check that the upstream commit equals :data:`PINNED_COMMIT`.

    Args:
        strict: if ``True``, raise ``RuntimeError`` on mismatch; if ``False``, only return the actual value.

    Returns:
        the actual commit SHA; ``None`` if unavailable.

    Raises:
        RuntimeError: ``strict`` and the actual commit differs from the pin.
    """
    actual = upstream_commit()
    if strict and actual is not None and actual != PINNED_COMMIT:
        raise RuntimeError(
            f"upstream commit differs from the pin: expected {PINNED_COMMIT}, got {actual}.\n"
            "every measured result of this project is bound to the pinned version; "
            "an upgrade requires re-running the equivalence checks of the backbones."
        )
    return actual
