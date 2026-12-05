"""Compile explicit, half-open local-frame Event schedules into latent conditions.

First average simultaneous events *within each frame/part*, then average the
four frames belonging to a VAE latent. No boundary rounding or gap filling.
Text features are frozen; aggregation never infers unmentioned body states.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import torch

PART_ORDER = ('rot', 'spin', 'lhand', 'rhand', 'lleg', 'rleg')
# These historical keys refer to viewer side, not anatomical side.
ANATOMICAL = {
    'root': ('rot',), 'trajectory': ('rot',), 'pelvis': ('rot',),
    'head': ('spin',), 'neck': ('spin',), 'spine': ('spin',), 'torso': ('spin',),
    'left_hand': ('rhand',), 'left_arm': ('rhand',),
    'right_hand': ('lhand',), 'right_arm': ('lhand',),
    'left_leg': ('rleg',), 'left_foot': ('rleg',),
    'right_leg': ('lleg',), 'right_foot': ('lleg',),
    'both_hands': ('lhand', 'rhand'), 'both_arms': ('lhand', 'rhand'),
    'both_legs': ('lleg', 'rleg'), 'whole_body': PART_ORDER,
}
LEGACY_HINTS = {**{p: (p,) for p in PART_ORDER},
                'spine': ('spin',), 'lower': ('lleg', 'rleg')}


def map_parts(parts: Sequence[str], *, space: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Never guess the coordinate convention of left/right from an identifier."""
    if space not in ('anatomical', 'judge_internal'):
        raise ValueError('part space must explicitly be anatomical or judge_internal')
    mapping = ANATOMICAL if space == 'anatomical' else LEGACY_HINTS
    mapped, unsupported = set(), set()
    for part in parts:
        if part in mapping:
            mapped.update(mapping[part])
        elif part not in ('unknown',):
            unsupported.add(part)
    return tuple(p for p in PART_ORDER if p in mapped), tuple(sorted(unsupported))


@dataclass(frozen=True)
class EventCondition:
    event_id: str
    start: int                         # local original-frame indices, [start,end)
    end: int
    parts: tuple[str, ...]              # explicit internal PART_ORDER keys
    text: str
    provenance: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if (not self.event_id or not isinstance(self.start, int) or isinstance(self.start, bool)
                or not isinstance(self.end, int) or isinstance(self.end, bool)
                or not 0 <= self.start < self.end):
            raise ValueError('Event requires an ID and nonempty integer [start,end)')
        if len(set(self.parts)) != len(self.parts) or set(self.parts) - set(PART_ORDER):
            raise ValueError('Event parts must be unique, explicit internal body groups')
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError('Event text must be explicit and nonempty')


def compile_conditions(events: Sequence[Sequence[EventCondition]],
                       embeddings: Sequence[torch.Tensor], lengths: Sequence[int],
                       padded_frames: int, *, text_dim: int = 768, downsample: int = 4) -> dict:
    """Produce [B,S,6,D] features and separate known/unknown/padding diagnostics.

    Empty schedules are valid. Out-of-range schedules are errors, not implicitly
    truncated. Intersections with a caption crop belong to the provenance-aware
    dataset adapter. Sorting IDs makes conflict pooling independent of input order.
    """
    if downsample != 4 or padded_frames <= 0 or padded_frames % downsample:
        raise ValueError('D1 uses four original frames per VAE latent')
    if not len(events) == len(embeddings) == len(lengths) or not events:
        raise ValueError('Batch schedule, embedding and length counts differ')
    nlat = padded_frames // downsample
    features = torch.zeros(len(events), nlat, len(PART_ORDER), text_dim)
    known = torch.zeros(len(events), nlat, len(PART_ORDER), dtype=torch.bool)
    valid = torch.zeros(len(events), nlat, dtype=torch.bool)
    conflicts = torch.zeros_like(known)
    frame_coverage = torch.zeros_like(features[..., 0])
    for b, (schedule, vectors, length) in enumerate(zip(events, embeddings, lengths)):
        if not isinstance(length, int) or not 0 < length <= padded_frames or length % 4:
            raise ValueError('Effective motion length must be positive and divisible by four')
        if vectors.shape != (len(schedule), text_dim) or vectors.device.type != 'cpu':
            raise ValueError('Frozen event vectors must be CPU [N,text_dim]')
        if not torch.isfinite(vectors).all():
            raise ValueError('Nonfinite frozen text feature')
        if len({e.event_id for e in schedule}) != len(schedule):
            raise ValueError('Duplicate event_id: cannot silently double-weight an event')
        valid[b, :length // 4] = True
        if not schedule:
            continue
        order = sorted(range(len(schedule)), key=lambda j: schedule[j].event_id)
        active = torch.zeros(padded_frames, len(PART_ORDER), len(schedule))
        for j, idx in enumerate(order):
            event = schedule[idx]
            if event.end > length:
                raise ValueError('Event extends beyond the effective caption motion')
            for part in event.parts:
                active[event.start:event.end, PART_ORDER.index(part), j] = 1
        counts = active.sum(-1)
        # Pooling before temporal downsampling avoids overweighting a short event
        # that overlaps only one frame of a four-frame latent cell.
        weights = active / counts.clamp_min(1)[..., None]
        weights = weights.reshape(nlat, 4, len(PART_ORDER), len(schedule)).mean(1)
        features[b] = torch.einsum('spe,ed->spd', weights, vectors[order].float())
        known[b] = counts.reshape(nlat, 4, len(PART_ORDER)).gt(0).any(1)
        conflicts[b] = counts.reshape(nlat, 4, len(PART_ORDER)).gt(1).any(1)
        frame_coverage[b] = counts.gt(0).float().reshape(nlat, 4, len(PART_ORDER)).mean(1)
    return {'event_condition': features, 'event_mask': known, 'valid': valid,
            'unknown': valid[..., None] & ~known, 'conflicts': conflicts,
            'frame_coverage': frame_coverage,
            'provenance': [[dict(e.provenance, event_id=e.event_id) for e in row] for row in events]}
