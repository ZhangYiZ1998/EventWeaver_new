#!/usr/bin/env python
"""Composition of events that overlap on the same channel at the same time (one generic rule, not configured per verb).

Rules (per channel, per pair):
  full containment (one [s, e) covers the other, identical included)             -> parallel: texts joined on the overlap
  partial overlap of >= tau                                                       -> parallel: texts joined on the overlap
  partial overlap < tau and overlap / shorter event duration > rho                -> parallel (a short event is not cut)
  partial overlap < tau and overlap / shorter event duration <= rho               -> window-boundary effect: cut at the
                                                                                     middle of the overlap, the earlier
                                                                                     event keeps [sA, mid), the later [mid, eB)
  tau = 0.5 s (about the typical boundary error of Judge windows), rho = 1/3 (a cut keeps >= 5/6 of the shorter event).
  Joined text: every event active at that time, ordered by (start, end descending, input index), joined with ", "
  (containment = "outer, inner"). Adjacent non-overlapping events are not merged; times without events give no segment
  (the caller records unknown).
Channels: part_to_channels maps each part to channels (e.g. lower -> both legs); include_action=True also puts every
event on the action channel (not by part, same rule for all events).
Invariants (AssertionError, never silent): (1) the output of a channel is disjoint and ordered; (2) the time union of the
output equals that of the channel's input events; (3) every event appears in at least one output segment of each of its
channels.
Returns (segments, registry): segments = {channel: [{'start', 'end', 'text', 'events': [index ...]}]}; registry = every
pair decision, every cut, every joined segment and every event without a channel.
"""
from collections import defaultdict

TAU, RHO, EPS = 0.5, 1.0 / 3.0, 1e-9


def _norm(events):
    out = []
    for i, ev in enumerate(events):
        if isinstance(ev, dict):
            s, e, part, text = ev['start'], ev['end'], ev['part'], ev['text']
        else:
            s, e, part, text = ev
        s, e = float(s), float(e)
        if not e > s:
            raise ValueError(f'event {i} has length <= 0: [{s}, {e})')
        parts = [part] if isinstance(part, str) else list(part or [])
        out.append({'id': i, 's': s, 'e': e, 'parts': parts, 'text': str(text)})
    return out


def _union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1] + EPS:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _compose_channel(ch, evs, tau, rho, reg):
    win = {x['id']: [x['s'], x['e']] for x in evs}
    order = sorted(evs, key=lambda x: (x['s'], -x['e'], x['id']))
    cuts = []
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            A, B = order[i], order[j]                      # A starts first (on a tie, A is longer)
            ov = min(A['e'], B['e']) - max(A['s'], B['s'])
            if ov <= EPS:
                continue
            contain = (A['s'] <= B['s'] + EPS and A['e'] >= B['e'] - EPS)
            ratio = ov / min(A['e'] - A['s'], B['e'] - B['s'])
            if contain:
                dec, why = 'concat', 'contain'
            elif ov >= tau - EPS:
                dec, why = 'concat', 'long'
            elif ratio > rho + EPS:
                dec, why = 'concat', 'ratio_guard'
            else:
                dec, why = 'cut', 'short_low_ratio'
            rec = {'kind': 'pair', 'channel': ch, 'a': A['id'], 'b': B['id'], 'overlap_s': round(ov, 6), 'ratio': round(ratio, 6),
                   'relation': 'contain' if contain else 'partial', 'decision': dec, 'reason': why}
            if dec == 'cut':
                mid = (B['s'] + A['e']) / 2.0
                rec['cut_at'] = round(mid, 6); cuts.append((A['id'], B['id'], mid))
            reg.append(rec)
    for a, b, mid in cuts:                                  # cuts only shorten, they never create a new overlap
        before = (list(win[a]), list(win[b]))
        na, nb = [win[a][0], min(win[a][1], mid)], [max(win[b][0], mid), win[b][1]]
        if na[1] - na[0] <= EPS or nb[1] - nb[0] <= EPS:    # an event cut on both sides could become empty -> keep the pair joined, record it
            reg.append({'kind': 'cut_skipped', 'channel': ch, 'a': a, 'b': b, 'at': round(mid, 6), 'reason': 'would_empty_event'})
            continue
        win[a], win[b] = na, nb
        reg.append({'kind': 'cut', 'channel': ch, 'a': a, 'b': b, 'at': round(mid, 6), 'a_before': before[0], 'a_after': list(win[a]),
                    'b_before': before[1], 'b_after': list(win[b])})
    rank = {x['id']: k for k, x in enumerate(order)}
    text = {x['id']: x['text'] for x in evs}
    bounds = sorted({t for w in win.values() for t in w if w[1] > w[0] + EPS})
    segs = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        act = sorted((i for i, w in win.items() if w[0] <= s + EPS and w[1] >= e - EPS and w[1] > w[0] + EPS), key=rank.get)
        if not act:
            continue
        if segs and segs[-1]['events'] == act and abs(segs[-1]['end'] - s) < EPS:
            segs[-1]['end'] = e
        else:
            segs.append({'start': s, 'end': e, 'events': act, 'text': ', '.join(text[i] for i in act)})
    for g in segs:
        if len(g['events']) > 1:
            reg.append({'kind': 'concat', 'channel': ch, 'start': round(g['start'], 6), 'end': round(g['end'], 6), 'events': g['events'], 'text': g['text']})
    # invariants
    for p, q in zip(segs[:-1], segs[1:]):
        assert p['end'] <= q['start'] + EPS, f'{ch}: output segments overlap'
    u_in = _union([(x['s'], x['e']) for x in evs]); u_out = _union([(g['start'], g['end']) for g in segs])
    assert len(u_in) == len(u_out) and all(abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6 for a, b in zip(u_in, u_out)), f'{ch}: output time union differs from the input'
    seen = {i for g in segs for i in g['events']}
    missing = [x['id'] for x in evs if x['id'] not in seen]
    assert not missing, f'{ch}: events {missing} silently dropped'
    return segs


def compose(events, part_to_channels, tau=TAU, rho=RHO, include_action=True, action_channel='action'):
    """events: [(start, end, part, text)] or dicts (start / end / part / text); any time unit consistent with tau
    (seconds by default); part is a string or a list."""
    evs = _norm(events)
    by_ch, reg = defaultdict(list), []
    for x in evs:
        chs = sorted({c for p in x['parts'] for c in part_to_channels.get(p, [])})
        if not chs:
            reg.append({'kind': 'no_part_channel', 'event': x['id'], 'parts': x['parts']})
        for c in chs:
            by_ch[c].append(x)
        if include_action:
            by_ch[action_channel].append(x)
    segments = {ch: _compose_channel(ch, lst, tau, rho, reg) for ch, lst in sorted(by_ch.items())}
    return segments, reg
