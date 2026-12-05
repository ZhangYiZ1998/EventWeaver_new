#!/usr/bin/env python3
"""Subgroup analysis: per-event exports -> grouped (+EventWeaver minus caption-only) changes, per generation seed, then
mean / sd over seeds.

    python experiments/subgroups/aggregate.py --gt-dir <dir>/GT \\
        --run pl:0:<dir>/pl_s00 --run pl:1:<dir>/pl_s01 ... --run ml:0:... --run cm:0:... --out groups.json

--run BACKBONE:SEED:DIR names the export_per_event.py output of one paired bank pair; every backbone needs the same
seeds (the paper: pl = part-latent, ml = MotionLab, cm = CMDM, seeds 0..19).
R@1 (gallery 64): the per-event hit averaged over the two rulers (metrics are averaged, never embeddings).
Phys: share of events whose whole-body direction verdict is 'agree'.
Groups (from the released test event clips; label rank from the training clips):
  verb_frequency      top-10 / rank 11-144 / least 143 (label rank by training-clip count)
  events_per_caption  1 / 2 / 3+ (events of the same caption record)
  relation            none / sequential / parallel
  window_length       <1 s / 1-2 s / >=2 s (event window at 30 fps)
  confidence          regular / low (low_confidence flag)
  macro_over_verbs    R@1 averaged over labels with >= 20 queries
  all                 all events
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RU = ('side_dirlr_s0', 'side_dirlr_s1')
DEFINITION = ('Subgroups: per-event exports -> grouped EW-minus-caption-only changes (per seed, then mean/sd over seeds).\n'
              'R@1_g64: per-event hit averaged over the two frozen rulers (metrics averaged, never embeddings); Phys: agree share.')


def stats(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None, n_seeds=len(v), n_pos=int((v > 0).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--gt-dir', type=Path, required=True)
    ap.add_argument('--run', action='append', required=True, metavar='BACKBONE:SEED:DIR')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from eventweaver import paths
    D = paths.data_root() / 'datasets/event'
    test = {}
    for line in open(D / 'test/clips.jsonl'):
        r = json.loads(line)
        test[r['clip_id']] = r
    train_c = collections.Counter(json.loads(l)['verb'] for l in open(D / 'train/clips.jsonl'))
    rank = {v: i for i, (v, _) in enumerate(train_c.most_common())}
    per_rec = collections.Counter(r['record_id'] for r in test.values())

    def groups(r):
        k = rank.get(r['verb'], 10**6)
        w = (r['window'][1] - r['window'][0] + 1) / 30.0
        n = per_rec[r['record_id']]
        return {'verb_frequency': 'top-10' if k < 10 else ('rank 11-144' if k < 144 else 'least 143'),
                'events_per_caption': '1' if n == 1 else ('2' if n == 2 else '3+'),
                'relation': 'none' if r['rel'] is None else ('parallel' if r['rel'] == 'parallel' else 'sequential'),
                'window_length': '<1 s' if w < 1 else ('1-2 s' if w < 2 else '>=2 s'),
                'confidence': 'low' if r['low_confidence'] else 'regular',
                'all': 'all events'}

    runs = collections.defaultdict(dict)
    for spec in a.run:
        bb, seed, d = spec.split(':', 2)
        if int(seed) in runs[bb]:
            raise ValueError(f'duplicate run {bb}:{seed}')
        runs[bb][int(seed)] = Path(d)
    seeds = {bb: sorted(v) for bb, v in runs.items()}
    if len({tuple(s) for s in seeds.values()}) != 1:
        raise ValueError(f'backbones have different seeds: {seeds}')
    gtt = np.load(a.gt_dir / 'tmr.npz'); gtd = np.load(a.gt_dir / 'dir.npz')
    ids_t = [str(x) for x in gtt['clip_id']]; ids_d = [str(x) for x in gtd['clip_id']]
    G_t = [groups(test[c]) for c in ids_t]; G_d = [groups(test[c]) for c in ids_d]
    verbs_t = np.asarray([test[c]['verb'] for c in ids_t])
    gt_hit = np.mean([gtt[f'GT__{r}__hit'] for r in RU], 0); gt_agree = gtd['GT'] == 'agree'
    dims = list(G_t[0])
    out = {'definition': DEFINITION, 'n_retrieval_events': int((~np.isnan(gt_hit)).sum()), 'n_phys_events': len(ids_d),
           'seeds': seeds[next(iter(seeds))], 'backbones': {}}
    for bb in runs:
        acc = collections.defaultdict(lambda: collections.defaultdict(list))
        verb_diff = collections.defaultdict(list)
        for seed in seeds[bb]:
            o = runs[bb][seed]
            t = np.load(o / 'tmr.npz'); d = np.load(o / 'dir.npz')
            if [str(x) for x in t['clip_id']] != ids_t or [str(x) for x in d['clip_id']] != ids_d:
                raise ValueError(f'{o}: event order differs from the GT export')
            hit = {r: np.mean([t[f'{r}__{u}__hit'] for u in RU], 0) for r in ('base', 'ew')}
            agr = {r: d[r] == 'agree' for r in ('base', 'ew')}
            for dim in dims:
                for g in sorted({x[dim] for x in G_t}):
                    m = np.asarray([x[dim] == g for x in G_t]) & ~np.isnan(gt_hit)
                    for r in ('base', 'ew'):
                        acc[('R1', dim, g)][r].append(hit[r][m].mean())
                    acc[('R1', dim, g)]['n'] = [int(m.sum())]
                    acc[('R1', dim, g)]['gt'] = [float(gt_hit[m].mean())]
                    m = np.asarray([x[dim] == g for x in G_d])
                    if m.any():
                        for r in ('base', 'ew'):
                            acc[('Phys', dim, g)][r].append(agr[r][m].mean())
                        acc[('Phys', dim, g)]['n'] = [int(m.sum())]
                        acc[('Phys', dim, g)]['gt'] = [float(gt_agree[m].mean())]
            ok = ~np.isnan(gt_hit)
            per_verb = {v: (hit['base'][ok & (verbs_t == v)].mean(), hit['ew'][ok & (verbs_t == v)].mean(),
                            int((ok & (verbs_t == v)).sum())) for v in np.unique(verbs_t[ok])}
            big = [v for v, (_, _, n) in per_verb.items() if n >= 20]
            for r, j in (('base', 0), ('ew', 1)):
                acc[('R1', 'macro_over_verbs', 'verbs with >=20 queries')][r].append(float(np.mean([per_verb[v][j] for v in big])))
            acc[('R1', 'macro_over_verbs', 'verbs with >=20 queries')]['n'] = [len(big)]
            for v in big:
                verb_diff[v].append(per_verb[v][1] - per_verb[v][0])
            verb_n = {v: per_verb[v][2] for v in big}
        rows = []
        for (metric, dim, g), x in acc.items():
            diff = np.asarray(x['ew']) - np.asarray(x['base'])
            rows.append(dict(metric=metric, dim=dim, group=g, n_events=x['n'][0], gt=x.get('gt', [None])[0],
                             base=stats(x['base'])['mean'], ew=stats(x['ew'])['mean'], change=stats(diff)))
        vd = sorted(((v, stats(x)) for v, x in verb_diff.items()), key=lambda z: z[1]['mean'])
        out['backbones'][bb] = dict(rows=rows, verbs_lowest_change=[dict(verb=v, n=verb_n[v], **s) for v, s in vd[:10]],
                                    n_verbs_negative=sum(s['mean'] < 0 for _, s in vd), n_verbs=len(vd))
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    for bb, b in out['backbones'].items():
        print('##', bb, 'labels with negative mean change', b['n_verbs_negative'], '/', b['n_verbs'])
        for r in b['rows']:
            c = r['change']
            sd = f"{c['sd']:.3f}" if c['sd'] is not None else '-'
            print(f"{r['metric']:4s} {r['dim']:18s} {r['group']:24s} n={r['n_events']:5d} base={r['base']:.3f} ew={r['ew']:.3f} "
                  f"d={c['mean']:+.3f}±{sd} pos={c['n_pos']}/{c['n_seeds']}")


if __name__ == '__main__':
    main()
