"""Per-channel standardisation of the 141-D features -- part of the data contract.

Why it is required
------------
The channels of the 141-D features differ in scale by two orders of magnitude: the rotation channels have GT std ~ 0.50, the planar velocity ``[138:140]``
only **0.0042**. Without standardisation the velocity channels contribute **0.0%** to the smooth-L1 loss,
so the model cannot learn them; yet they are integrated into the trajectory, and root drift falls below the level of a zero model
(measured ratio 1.08-1.30).

The upstream ``CMDM/utils/datasets.py:90`` has ``(motion - mean) / std``;
a first port missed it because the recipe comparison covered optimiser hyperparameters but not the data pipeline.

Convention (do not change casually; a change is a change of the data contract)
--------------------------------------
* statistics from the **train split** only; val/test frames are never read.
* **training and loss in standardised space**; **every physical diagnostic (geodesic error / FK MPJPE / root drift)
  must first go back to the original scale with :meth:`inverse`** -- "millimetres" in standardised space mean nothing.
* checkpoints must record :attr:`sha256`. Decoding with a mean/std different from training **silently** produces
  motion at the wrong scale, one of the hardest failures to notice in this chain.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Final

import numpy as np
import torch

from eventweaver import paths as _paths

#: default location of the frozen artifact.
DEFAULT_NORM_PATH: Final[Path] = (
    _paths.asset_dir("generators") / "feat141_norm.npz"
)

DIM: Final[int] = 141

__all__ = ["DEFAULT_NORM_PATH", "DIM", "Feat141Normalizer", "load_feat141_norm"]


class Feat141Normalizer:
    """Per-channel z-score: ``forward`` into standardised space, ``inverse`` back to the original scale.

    Args:
        path: ``feat141_norm.npz`` (with ``mean``/``std``, 141 dimensions each).
        device / dtype: tensor placement.

    Attributes:
        sha256: hash of the artifact file, written into checkpoints for comparison.
    """

    def __init__(self, path: Path | str | None = None,
                 device: torch.device | str = "cpu",
                 dtype: torch.dtype = torch.float32) -> None:
        self.path = Path(path) if path is not None else DEFAULT_NORM_PATH
        if not self.path.is_file():
            raise FileNotFoundError(
                f"missing feature-standardisation artifact {self.path}; "
                "it is part of the generator assets (docs/CHECKPOINTS.md).")
        z = np.load(self.path)
        for k in ("mean", "std"):
            if k not in z or z[k].shape != (DIM,):
                raise ValueError(f"`{k}` of {self.path} must be ({DIM},), got "
                                 f"{z[k].shape if k in z else 'missing'}")
        if not np.all(z["std"] > 0):
            raise ValueError(f"the std of {self.path} has non-positive values (division by zero)")
        self.mean = torch.as_tensor(z["mean"], dtype=dtype, device=device)
        self.std = torch.as_tensor(z["std"], dtype=dtype, device=device)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        mp = self.path.with_suffix(".manifest.json")
        self.manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}

    def to(self, device: torch.device | str) -> "Feat141Normalizer":
        """Move to the target device in place and return self."""
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self

    @staticmethod
    def _check(x: torch.Tensor) -> None:
        if x.shape[-1] != DIM:
            raise ValueError(f"expected last dimension {DIM}, got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Original scale -> standardised space."""
        self._check(x)
        return (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

    __call__ = forward

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Standardised space -> original scale. **Apply before computing any physical metric.**"""
        self._check(x)
        return x * self.std.to(x.dtype) + self.mean.to(x.dtype)

    def __repr__(self) -> str:  # pragma: no cover
        n = self.manifest.get("n_frames")
        return (f"Feat141Normalizer(sha256={self.sha256[:12]}…, "
                f"n_frames={n:,})" if n else f"Feat141Normalizer(sha256={self.sha256[:12]}…)")


def load_feat141_norm(path: Path | str | None = None,
                      device: torch.device | str = "cpu") -> Feat141Normalizer:
    """Convenience constructor."""
    return Feat141Normalizer(path, device)
