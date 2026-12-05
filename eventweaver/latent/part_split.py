"""Split 141-D features into six parts and back.

The channel mapping is not hard-coded here but read from the frozen artifact ``configs/part_split_6.yaml``
(``part6-v1``). That yaml derives from the joint groups of the Judge model; it is validated on loading
(disjoint and exhaustive, see :meth:`PartSplit.from_spec`).

**Naming trap**: ``lhand`` / ``lleg`` keep the Judge's **observer-view** names and hold the SMPL
**right** limbs. No code may infer anatomical left / right from a part name -- use
:func:`PartSplit.anatomical`. Mirror augmentation must be implemented and tested by joint index.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Final, Mapping

import torch
import yaml

#: fixed order of the parts on the ``P`` axis of tensors. **Do not change**: checkpoints are bound to it.
PART_ORDER: Final[tuple[str, ...]] = ("rot", "spin", "lhand", "rhand", "lleg", "rleg")

#: the frozen part split artifact.
DEFAULT_SPEC_PATH: Final[Path] = (
    Path(__file__).resolve().parent / "configs" / "part_split_6.yaml"
)

_SLICE_RE: Final[re.Pattern[str]] = re.compile(r"\[(\d+):(\d+)\]")


def _parse_channels(expr: str) -> list[int]:
    """Expand ``"[0:6] + [18:24]"`` into a list of channel indices."""
    out: list[int] = []
    for lo, hi in _SLICE_RE.findall(expr):
        out.extend(range(int(lo), int(hi)))
    if not out:
        raise ValueError(f"no channel could be parsed from {expr!r}")
    return out


@dataclass(frozen=True)
class PartSplit:
    """Six-part channel mapping. Construct with :meth:`from_spec`, do not instantiate directly.

    Attributes:
        total_dim: total dimension of one frame, should be 141.
        channels: part name -> channel indices of the part (ascending).
        anatomical_names: part name -> anatomical names of its SMPL joints.
        schema_version: version of the source yaml, for provenance.
    """

    total_dim: int
    channels: Mapping[str, tuple[int, ...]]
    anatomical_names: Mapping[str, tuple[str, ...]]
    schema_version: str

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_spec(cls, path: Path | str | None = None) -> "PartSplit":
        """Load ``part_split_6.yaml`` and validate it.

        Raises:
            ValueError: the split is not "disjoint and exhaustive", or the set of parts differs from :data:`PART_ORDER`.
        """
        spec_path = Path(path) if path is not None else DEFAULT_SPEC_PATH
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

        total = int(spec["total_dim"])
        chans = {p["name"]: tuple(_parse_channels(p["channels"])) for p in spec["parts"]}
        anat = {p["name"]: tuple(p.get("smpl_anatomical", ())) for p in spec["parts"]}

        if set(chans) != set(PART_ORDER):
            raise ValueError(f"part set mismatch: yaml gives {sorted(chans)}, expected {sorted(PART_ORDER)}")

        seen: set[int] = set()
        for name, cs in chans.items():
            dup = seen & set(cs)
            if dup:
                raise ValueError(f"channels of part {name!r} overlap with other parts: {sorted(dup)[:8]}")
            seen |= set(cs)
        if seen != set(range(total)):
            missing = sorted(set(range(total)) - seen)
            raise ValueError(f"channels do not cover [0,{total}): {len(missing)} missing, e.g. {missing[:8]}")

        return cls(total_dim=total, channels=chans, anatomical_names=anat,
                   schema_version=str(spec["schema_version"]))

    # ------------------------------------------------------------------ properties
    @cached_property
    def part_dims(self) -> dict[str, int]:
        """Part name -> number of channels of the part."""
        return {name: len(self.channels[name]) for name in PART_ORDER}

    @cached_property
    def _index(self) -> dict[str, torch.Tensor]:
        return {n: torch.as_tensor(self.channels[n], dtype=torch.long) for n in PART_ORDER}

    @cached_property
    def _inverse(self) -> torch.Tensor:
        """Permutation index restoring the original channel order from the concatenation in :data:`PART_ORDER`."""
        concat = torch.cat([self._index[n] for n in PART_ORDER])
        inv = torch.empty(self.total_dim, dtype=torch.long)
        inv[concat] = torch.arange(self.total_dim, dtype=torch.long)
        return inv

    def anatomical(self, part: str) -> tuple[str, ...]:
        """The SMPL anatomical joint names of the part. **Use this for left / right, not the part name.**"""
        return self.anatomical_names[part]

    # ------------------------------------------------------------------ operations
    def split(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Split ``[..., 141]`` into six ``[..., d_p]``.

        Args:
            x: tensor whose last axis is :attr:`total_dim`.

        Returns:
            ``dict`` ordered by :data:`PART_ORDER` (insertion-ordered since Python 3.7).
        """
        if x.shape[-1] != self.total_dim:
            raise ValueError(f"last axis should be {self.total_dim}, got {x.shape[-1]}")
        return {n: x.index_select(-1, self._index[n].to(x.device)) for n in PART_ORDER}

    def join(self, parts: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Inverse of :meth:`split`, restores value by value."""
        missing = set(PART_ORDER) - set(parts)
        if missing:
            raise ValueError(f"missing parts: {sorted(missing)}")
        concat = torch.cat([parts[n] for n in PART_ORDER], dim=-1)
        if concat.shape[-1] != self.total_dim:
            raise ValueError(f"last axis after concatenation is {concat.shape[-1]}, should be {self.total_dim}")
        return concat.index_select(-1, self._inverse.to(concat.device))

    def stack(self, parts: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Stack equal-width part tensors into ``[..., P, D]``, P axis in :data:`PART_ORDER`."""
        widths = {parts[n].shape[-1] for n in PART_ORDER}
        if len(widths) != 1:
            raise ValueError(f"stack requires six parts of equal width, got widths {sorted(widths)}")
        return torch.stack([parts[n] for n in PART_ORDER], dim=-2)

    def unstack(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Inverse of :meth:`stack`."""
        if z.shape[-2] != len(PART_ORDER):
            raise ValueError(f"second-to-last axis should be {len(PART_ORDER)}, got {z.shape[-2]}")
        return {n: z.select(-2, i) for i, n in enumerate(PART_ORDER)}


def load_part_split(path: Path | str | None = None) -> PartSplit:
    """Module-level convenience entry, equivalent to :meth:`PartSplit.from_spec`."""
    return PartSplit.from_spec(path)
