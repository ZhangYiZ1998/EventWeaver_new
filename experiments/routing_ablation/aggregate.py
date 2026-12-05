#!/usr/bin/env python3
"""Multi-seed summary of the event-routing ablation (paper: six arms x 20 generation seeds).

Reads the comparison runs written by scripts/evaluate.py compare and does not recompute any per-arm or paired metric,
except the per-sample interval of the interaction term (cluster bootstrap of eventweaver.evaluation.paired_sequence).

    python experiments/routing_ablation/aggregate.py \
        --run 0=<score dir of seed 0> [--run 0=<another dir of seed 0> ...] --run 1=<...> ... \
        [--alias B0_35=B0 ...] --out <prefix>

Arms are B0 (caption-only), F0, E00, E10, E01 and E11 (= the full EventWeaver model); pairs are
F0-B0, E00-F0, E10-E00, E01-E00, E11-E10, E11-E01, and E11-B0 for the full-model-vs-caption-only block.
A seed may be scored in several comparison runs (e.g. one run for B0..E01, one adding E11): each arm is read from the
first --run of that seed whose sequence metrics contain it, each pair from the first run that lists it.
An arm that also appears in the event-level table of another run of the same seed must give the same event-level
readings there (|diff| <= 1e-6), otherwise the runs did not score the same bank.
--alias maps run labels to arm names (e.g. B0_35=B0 when a run labelled the caption-only arm B0_35).

Writes <prefix>.json with two blocks
  ablation : per-arm level, the six paired differences, and the interaction (E11 - E10) - (E01 - E00)
  e11_b0   : E11 vs B0 in the schema of `scripts/evaluate.py aggregate` (pair / seeds / n_seeds / runs / level / paired)
and <prefix>_ablation.md, <prefix>_e11_b0.md.
Statistics: std is the sample standard deviation (ddof=1); event-level paired differences average the two event-level
rulers and count a seed in n_seeds_ci_excludes_0 only when both rulers' 95% intervals exclude 0 on the same side.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eventweaver.evaluation import comparison as C  # noqa: E402
from eventweaver.evaluation import paired_sequence as PS  # noqa: E402
from eventweaver.evaluation.tmr_support import shard_rows  # noqa: E402

ARMS = ['B0', 'F0', 'E00', 'E10', 'E01', 'E11']
PAIRS = [('F0', 'B0'), ('E00', 'F0'), ('E10', 'E00'), ('E01', 'E00'), ('E11', 'E10'), ('E11', 'E01')]
FULL_PAIR = ('E11', 'B0')
LOWER_BETTER = {'seq_MMDist', 'seq_FID', 'ev_MMDist', 'ev_FID', 'judge_fpr'}
CONSISTENCY_TOL = 1e-6
INTERACTION = '(E11 - E10) - (E01 - E00); seq_*_cos: per-sample, cluster-bootstrap interval over source groups; ' \
              'other metrics: difference of per-arm values or of paired differences (no per-seed interval)'


def locate(dirs, alias):
    """{arm: (dir, label)}, {'A-B': (dir, label_a, label_b)} and the event-level duplicates of one seed's runs."""
    arms, pairs, dup = {}, {}, []
    unify = lambda l: alias.get(l, l)  # noqa: E731
    comps = [(d, C.read_comparison(d)) for d in dirs]
    for d, c in comps:
        for lab in c['sequence']:
            arms.setdefault(unify(lab), (d, lab))
        for p in c['pairs']:
            a, _, b = p.partition('-')
            pairs.setdefault(f'{unify(a)}-{unify(b)}', (d, a, b))
    for d, c in comps:
        level = json.loads((d / 'event_tmr' / 'summary.json').read_text())['level']
        for lab in level:
            u = unify(lab)
            if u in arms and arms[u][0] != d:
                dup.append((u, d, lab))
    return arms, pairs, dup, dict(comps)


def event_level(d, label):
    L = json.loads((Path(d) / 'event_tmr' / 'summary.json').read_text())['level'][label]
    return {k: L[v]['mean'] for k, v in C.EV_LEVEL.items()}


def interaction(arms, grp_of):
    L = {u: PS.load(arms[u][0] / f'long_{C.key(arms[u][1])}') for u in ('E11', 'E10', 'E01', 'E00')}
    ids = L['E00'][0]
    if any(L[u][0] != ids for u in L):
        raise SystemExit('interaction: the four arms are not in the same sample order')
    grp = np.array([grp_of[k] for k in ids])
    out = {}
    for name, j in (('seq_text_cos', 1), ('seq_gt_cos', 2)):
        d = (L['E11'][j] - L['E10'][j]) - (L['E01'][j] - L['E00'][j])
        out[name] = (float(d.mean()), PS.boot(d, grp))
    return out


def build(runs: dict, alias: dict, allow_partial: bool = False):
    """runs: {seed: [comparison dirs]} -> summary dict."""
    grp_of = {k: r['group'] for k, r in shard_rows(['base_test', 'adapt_test']).items()}
    seeds = sorted(runs)
    per, used, missing, consistency = {}, {}, {}, []
    for s in seeds:
        arms, pairs, dup, comps = locate([Path(d) for d in runs[s]], alias)
        want = [f'{a}-{b}' for a, b in PAIRS] + ['-'.join(FULL_PAIR)]
        miss = [u for u in ARMS if u not in arms] + [p for p in want if p not in pairs]
        if miss and not allow_partial:
            raise SystemExit(f'seed {s}: missing {miss}')
        missing[s] = miss
        lv = {u: C.arm_metrics(d, comps[d], lab) for u, (d, lab) in arms.items()}
        for u, d, lab in dup:
            ref = event_level(*arms[u])
            diff = max(abs(event_level(d, lab)[k] - ref[k]) for k in ref)
            consistency.append(dict(seed=s, arm=u, run=str(d), label=lab, max_abs_diff_event_level=diff))
        pv = {p: C.pair_metrics(d, comps[d], a, b) for p, (d, a, b) in pairs.items() if p != '-'.join(FULL_PAIR)}
        fp = pairs.get('-'.join(FULL_PAIR))
        per[s] = dict(level=lv, paired=pv, inter=interaction(arms, grp_of) if all(u in arms for u in ('E11', 'E10', 'E01', 'E00')) else None,
                      full=C.pair_metrics(fp[0], comps[fp[0]], fp[1], fp[2]) if fp else None)
        used[s] = dict(arms={u: [str(d), lab] for u, (d, lab) in arms.items()}, pairs={p: str(v[0]) for p, v in pairs.items()})
    bad = [c for c in consistency if c['max_abs_diff_event_level'] > CONSISTENCY_TOL]
    if bad:
        raise SystemExit(f'an arm gives different event-level readings in two runs of one seed: {bad}')
    keys = list(next(iter(per.values()))['level']['B0'])
    ab = dict(level={}, paired={}, interaction={})
    for u in ARMS:
        ss = [s for s in seeds if u in per[s]['level']]
        if ss:
            ab['level'][u] = {k: C.stats({s: per[s]['level'][u][k] for s in ss}) for k in keys}
    for a, b in PAIRS:
        p = f'{a}-{b}'
        ss = [s for s in seeds if p in per[s]['paired']]
        if ss:
            ab['paired'][p] = {k: dict(C.stats({s: per[s]['paired'][p][0][k] for s in ss}),
                                       n_seeds_ci_excludes_0=sum(per[s]['paired'][p][1][k] for s in ss))
                               for k in per[ss[0]]['paired'][p][0]}
    ss = [s for s in seeds if per[s]['inter']]
    if ss:
        for name in ('seq_gt_cos', 'seq_text_cos'):
            ab['interaction'][name] = dict(C.stats({s: per[s]['inter'][name][0] for s in ss}),
                                           n_seeds_ci_excludes_0=sum(C.excludes0(per[s]['inter'][name][1]) for s in ss),
                                           ci95_by_seed={s: per[s]['inter'][name][1] for s in ss})
        for k in keys:
            ab['interaction'][k] = C.stats({s: per[s]['level']['E11'][k] - per[s]['level']['E10'][k]
                                            - per[s]['level']['E01'][k] + per[s]['level']['E00'][k] for s in ss})
        for k in C.EV_PAIRED:
            ab['interaction'][k + '_paired'] = C.stats({s: per[s]['paired']['E11-E10'][0][k] - per[s]['paired']['E01-E00'][0][k] for s in ss})
    ab['interaction_definition'] = INTERACTION
    ss = [s for s in seeds if per[s]['full'] and 'E11' in per[s]['level'] and 'B0' in per[s]['level']]
    full = None
    if ss:
        full = dict(pair='-'.join(FULL_PAIR), seeds=ss, n_seeds=len(ss), runs={s: used[s] for s in ss},
                    level={u: {k: C.stats({s: per[s]['level'][u][k] for s in ss}) for k in keys} for u in ('B0', 'E11')},
                    paired={k: dict(C.stats({s: per[s]['full'][0][k] for s in ss}),
                                    n_seeds_ci_excludes_0=sum(per[s]['full'][1][k] for s in ss)) for k in per[ss[0]]['full'][0]})
    return dict(schema='eventweaver.routing_ablation.multiseed.v1', utc=C.utc(), seeds=seeds,
                missing={s: m for s, m in missing.items() if m}, runs=used, consistency=consistency, ablation=ab, e11_b0=full)


def f(x, nd=3):
    return '-' if x is None else f'{x:.{nd}f}'


def md_ablation(o):
    ab = o['ablation']
    arms = [u for u in ARMS if u in ab['level']]
    L = [f"# Event-routing ablation over generation seeds ({o['utc'][:19]}Z)", '',
         f"Seeds: {o['seeds']}; missing: {o['missing'] or 'none'}. Mean +- sample std; (lower) = lower is better.", '', '## Per arm', '',
         '| metric | ' + ' | '.join(f"{u} (n={ab['level'][u]['seq_R01']['n']})" for u in arms) + ' |', '|---' * (1 + len(arms)) + '|']
    for k in ab['level']['B0']:
        nd = 2 if k in ('seq_FID', 'seq_Diversity', 'ev_Diversity') else 3
        L.append(f"| {k}{' (lower)' if k in LOWER_BETTER else ''} | " + ' | '.join(
            f"{f(ab['level'][u][k]['mean'], nd)} +- {f(ab['level'][u][k]['std'], nd)}" for u in arms) + ' |')
    L += ['', '## Paired differences a - b: mean +- std | seeds whose interval excludes 0', '',
          '| metric | ' + ' | '.join(ab['paired']) + ' |', '|---' * (1 + len(ab['paired'])) + '|']
    for k in next(iter(ab['paired'].values())):
        L.append(f'| {k} | ' + ' | '.join(
            f"{ab['paired'][p][k]['mean']:+.4f} +- {f(ab['paired'][p][k]['std'], 4)} | {ab['paired'][p][k]['n_seeds_ci_excludes_0']}/{ab['paired'][p][k]['n']}"
            for p in ab['paired']) + ' |')
    if ab['interaction']:
        I = ab['interaction']
        L += ['', f"## Interaction {ab['interaction_definition']}", '']
        for k in ('seq_gt_cos', 'seq_text_cos'):
            L.append(f"- {k}: {I[k]['mean']:+.4f} +- {f(I[k]['std'], 4)} (interval excludes 0 in {I[k]['n_seeds_ci_excludes_0']}/{I[k]['n']} seeds)")
        L.append('- others (mean +- std): ' + ', '.join(f"{k} {I[k]['mean']:+.4f} +- {f(I[k]['std'], 4)}" for k in
                 ('seq_R01', 'seq_MMDist', 'dir_agree', 'judge_succ', 'ev_R01_paired', 'ev_MMDist_paired', 'ev_side_paired', 'ev_direction_paired') if k in I))
    return '\n'.join(L) + '\n'


def md_full(p):
    L = [f"### {p['pair']} ({p['n_seeds']} generation seeds: {p['seeds']})", '',
         '| metric | B0 mean +- std | E11 mean +- std | paired mean +- std | seeds excluding 0 |', '|---|---|---|---|---|']
    for k in p['level']['B0']:
        q = p['paired'].get(k)
        pd = '' if not q else f"{q['mean']:+.3f} +- {f(q['std'])}"
        pc = '' if not q else f"{q['n_seeds_ci_excludes_0']}/{p['n_seeds']}"
        L.append(f"| {k} | {f(p['level']['B0'][k]['mean'])} +- {f(p['level']['B0'][k]['std'])} | {f(p['level']['E11'][k]['mean'])} +- "
                 f"{f(p['level']['E11'][k]['std'])} | {pd} | {pc} |")
    for k in ('seq_gt_cos', 'seq_text_cos'):
        q = p['paired'][k]
        L.append(f"| {k} (paired only) | | | {q['mean']:+.4f} +- {f(q['std'], 4)} | {q['n_seeds_ci_excludes_0']}/{p['n_seeds']} |")
    return '\n'.join(L) + '\n'


def parse_kv(items, what):
    out = []
    for it in items:
        k, sep, v = it.partition('=')
        if not sep or not k or not v:
            raise SystemExit(f'{what}: expected KEY=VALUE, got {it!r}')
        out.append((k, v))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--run', action='append', required=True, metavar='SEED=DIR', help='a comparison run of one generation seed (repeatable)')
    ap.add_argument('--alias', action='append', default=[], metavar='LABEL=ARM', help='arm name of a run label')
    ap.add_argument('--allow-partial', action='store_true', help='keep seeds with missing arms / pairs (they enter only the statistics they have)')
    ap.add_argument('--out', type=Path, required=True, help='output prefix')
    a = ap.parse_args(argv)
    runs = defaultdict(list)
    for s, d in parse_kv(a.run, '--run'):
        runs[int(s)].append(d)
    alias = dict(parse_kv(a.alias, '--alias'))
    if bad := sorted(set(alias.values()) - set(ARMS)):
        raise SystemExit(f'--alias: unknown arm names {bad}; arms are {ARMS}')
    o = build(dict(runs), alias, a.allow_partial)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    C.write_json(a.out.with_suffix('.json'), o)
    Path(f'{a.out}_ablation.md').write_text(md_ablation(o))
    if o['e11_b0']:
        Path(f'{a.out}_e11_b0.md').write_text(md_full(o['e11_b0']))
    print(md_ablation(o))
    return 0


if __name__ == '__main__':
    sys.exit(main())
