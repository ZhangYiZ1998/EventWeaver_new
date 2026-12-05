"""Subset of the paper's a1_slots_compat.py used by event-level TMR scoring: SIDES, is_legacy, legacy_slots, split_side."""

from __future__ import annotations


SIDES = ('left', 'right')


def split_side(token):
    """`left_hand` -> ('left', 'hand'); `hand` -> (None, 'hand')."""
    s = str(token)
    for side in SIDES:
        if s.startswith(side + '_'):
            return side, s[len(side) + 1:]
    return None, s


def is_legacy(sl: dict) -> bool:
    """Old-schema test: has a `side` or `effector` key (the new schema has neither)."""
    return 'side' in sl or 'effector' in sl


def legacy_slots(sl: dict | None) -> dict:
    """New schema -> old view. An old schema is returned unchanged."""
    sl = sl or {}
    if is_legacy(sl):
        return dict(sl)
    out = {k: v for k, v in sl.items() if k not in ('body_parts',)}
    parts, sides = [], set()
    for t in (sl.get('body_parts') or []):
        side, part = split_side(t)
        if side:
            sides.add(side)
        if part not in parts:
            parts.append(part)
    if parts:
        out['body_parts'] = parts
    if len(sides) == 1:
        out['side'] = next(iter(sides))
    elif len(sides) == 2:
        out['side'] = 'both'
    return out
