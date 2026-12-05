#!/usr/bin/env python3
"""Emit the LaTeX body of the subgroup table directly from aggregate.py's output (no hand-copied values).

    python experiments/subgroups/make_table.py --groups groups.json --out table_rows.tex

Columns: events, GT R@1, R@1 change for part-latent / MotionLab / CMDM, GT Phys, Phys change for the three backbones.
Phys cells are left empty ('--') for groups with fewer than 30 direction-scored events.
"""
import argparse
import json
from pathlib import Path

B = ('pl', 'ml', 'cm')
SPEC = [('All events', ('all', 'all events')),
        ('Label macro avg.$^{\\ast}$', ('macro_over_verbs', 'verbs with >=20 queries')),
        ('Ten most frequent labels', ('verb_frequency', 'top-10')), ('Labels ranked 11--144', ('verb_frequency', 'rank 11-144')),
        ('143 rarest labels', ('verb_frequency', 'least 143')),
        ('One event per caption', ('events_per_caption', '1')), ('Two events', ('events_per_caption', '2')),
        ('Three or more events', ('events_per_caption', '3+')),
        ('No relation', ('relation', 'none')), ('Ordered relation', ('relation', 'sequential')), ('Parallel relation', ('relation', 'parallel')),
        ('Window $<1$\\,s', ('window_length', '<1 s')), ('Window 1--2\\,s', ('window_length', '1-2 s')),
        ('Window $\\geq2$\\,s', ('window_length', '>=2 s')),
        ('Regular confidence', ('confidence', 'regular')), ('Low confidence', ('confidence', 'low'))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--groups', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    g = json.loads(a.groups.read_text())
    row = {bb: {(r['metric'], r['dim'], r['group']): r for r in g['backbones'][bb]['rows']} for bb in B}
    f = lambda x: f'{x:.3f}'   # noqa: E731
    lines = []
    for name, key in SPEC:
        r = {bb: row[bb][('R1',) + key] for bb in B}
        n = r['pl']['n_events']
        cells = [f'{n:,}' if key[0] != 'macro_over_verbs' else f'{n} labels',
                 '--' if key[0] == 'macro_over_verbs' else f(r['pl']['gt'])] + [f(r[bb]['change']['mean']) for bb in B]
        p = {bb: row[bb].get(('Phys',) + key) for bb in B}
        if p['pl'] is None or p['pl']['n_events'] < 30:
            cells += ['--'] * 4
        else:
            cells += [f(p['pl']['gt'])] + [f(p[bb]['change']['mean']) for bb in B]
        lines.append(name + ' & ' + ' & '.join(cells) + r' \\')
    out = '\n'.join(lines)
    a.out.write_text(out + '\n')
    print(out)


if __name__ == '__main__':
    main()
