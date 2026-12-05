"""Spatio-temporal routing of event conditions (routing ablation, part-latent +EventWeaver backbone).

The five modes change only where an event acts. The event set, the event text vectors, the aggregation, the fusion
block and the backbone stay as in the full model:

  F0   null event      ActiveEvents(s, p) = {}                              -> all-zero condition (fusion block kept)
  E00  global event    ActiveEvents(s, p) = AllEvents                       -> time spans [0, L), all six parts
  E10  temporal event  ActiveEvents(s, p) = {i | M_t(i, s)}                 -> all six parts, time span kept
  E01  part event      ActiveEvents(s, p) = {i | M_p(i, p)}                 -> time span [0, L), parts kept
  E11  full event      ActiveEvents(s, p) = {i | M_t(i, s) and M_p(i, p)}   -> unchanged (the released model)

Routing rewrites (start, end, parts) of each EventCondition; the result goes through the unchanged condition compiler
(eventweaver.fusion.conditions.compile_conditions), so aggregation is still the per-frame, per-part mean followed by the
4-frame latent mean, uncovered cells are zero, and padding frames are excluded by the compiler.
An event without parts acts on no cell in E11; to keep the event set identical across modes it keeps empty parts in
every mode (the released event data has no such event).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from eventweaver.fusion.conditions import PART_ORDER, EventCondition

MODES = ('F0', 'E00', 'E10', 'E01', 'E11')
USES_TIME = {'F0': None, 'E00': False, 'E10': True, 'E01': False, 'E11': True}
USES_PART = {'F0': None, 'E00': False, 'E10': False, 'E01': True, 'E11': True}


def route_events(events: Sequence[EventCondition], length: int, mode: str) -> list[EventCondition]:
    """Rewrite the spans of one sample's events for a mode. length = the sample's valid frame count."""
    if mode not in MODES:
        raise ValueError(f'unknown routing mode {mode!r}; allowed: {MODES}')
    if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
        raise ValueError('the valid length must be a positive integer')
    events = list(events)
    for e in events:
        if not isinstance(e, EventCondition):
            raise TypeError('route_events accepts EventCondition only')
        if e.end > length:
            raise ValueError(f'{e.event_id}: event ends after the valid length (invalid before routing; not clipped)')
    if mode == 'E11':
        return events                                   # the original objects
    if mode == 'F0':
        return []
    out = []
    for e in events:
        start, end = (e.start, e.end) if USES_TIME[mode] else (0, length)
        parts = e.parts if (USES_PART[mode] or not e.parts) else PART_ORDER
        prov = dict(e.provenance, route_mode=mode, route_original=dict(start=e.start, end=e.end, parts=list(e.parts)))
        out.append(replace(e, start=start, end=end, parts=tuple(parts), provenance=prov))
    return out


def route_batch(events: Sequence[Sequence[EventCondition]], lengths: Sequence[int], mode: str):
    if len(events) != len(lengths):
        raise ValueError('events and lengths differ in length')
    return [route_events(ev, int(n), mode) for ev, n in zip(events, lengths)]
