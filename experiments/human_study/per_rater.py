"""Per-rater readings and pairwise raw agreement for the generation comparison (two-rater appendix reading).
Answers are read and mapped exactly as in score_pairs (load_results / to_attr / to_arm, item bootstrap seed 0); the hard
checks of score_pairs run first in a subprocess. The first rater = legacy-round answers on the kept pair items + the
attribute-only bundle.
usage: python -m experiments.human_study.per_rater --full-internal .. --full-results .. --attr-internal .. --attr-results ..
       --legacy-internal .. --legacy-results .. --study-root DIR --out DIR
"""
import argparse
import json
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path
import numpy as np
from experiments.human_study import pair_stats as AP
from experiments.human_study import score_pairs as A2


def main():
    ap = argparse.ArgumentParser()
    for k in ('full', 'attr', 'legacy'):
        ap.add_argument(f'--{k}-internal', type=Path, required=True); ap.add_argument(f'--{k}-results', type=Path, nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--study-root', type=Path, required=True)
    a = ap.parse_args()
    args = [x for k in ('full', 'attr', 'legacy') for x in (f'--{k}-internal', str(getattr(a, f'{k}_internal')), f'--{k}-results', *map(str, getattr(a, f'{k}_results')))]
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, '-m', 'experiments.human_study.score_pairs', *args, '--study-root', str(a.study_root), '--out', td],
                           capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2])
        if r.returncode != 0:
            print(r.stderr, file=sys.stderr); sys.exit(2)
    IF, IA, IL = (json.load(open(p)) for p in (a.full_internal, a.attr_internal, a.legacy_internal))
    acc = json.load(open(IF['acceptance']['path']))['version']
    A2.VALID['attr'] = {q: A2.ATTR_OPTS[q] for q in A2.ACC_ATTR_QS[acc]}
    items = {it['item_id']: it for it in IF['items'] if it['role'] == 'main'}
    RF = A2.load_results(IF, a.full_results, {'pair', 'attr'}, A2.VALID)
    RA = A2.load_results(IA, a.attr_results, {'attr'}, A2.VALID)
    RL = A2.load_results(IL, a.legacy_results, {'pair'}, {'pair': A2.VALID['pair']})
    R = {p: dict(x) for p, x in RF.items()}
    r1 = 'R1:' + next(iter(RL)); R[r1] = {i: x for i, x in next(iter(RL.values())).items() if i in items}; R[r1].update(next(iter(RA.values())))
    rng = np.random.default_rng(AP.SEED)
    lab = lambda it, q, v: A2.to_attr(it, v) if q == 'attr' else AP.to_arm(it, v)
    sel = lambda *st: [i for i, it in items.items() if it['stratum'] in st]
    rnd, jd, am = sel('E1', 'E2', 'E3'), sel('JD_EW', 'JD_CO'), sel('ATTR_DIR', 'ATTR_SIDE', 'ATTR_MANNER')
    out = {'not_preregistered_reading': True, 'acceptance_version': acc, 'raters': {}}
    for p, X in R.items():
        def L(ids, q):
            return [lab(items[i], q, X[i][q]) for i in ids if i in X]
        o = L(rnd, 'overall'); e = L(rnd, 'event'); dec = [x for x in o if x in ('EW', 'CO')]
        d = {'pair_random_overall': {'EW': np.mean([x == 'EW' for x in o]), 'CO': np.mean([x == 'CO' for x in o]), 'similar': np.mean([x == 'similar' for x in o]),
                                     'EW_share_of_decided': AP.boot([x == 'EW' for x in dec], rng), 'n': len(o)},
             'pair_random_event_EW_only_minus_CO_only': AP.boot([(x == 'EW') - (x == 'CO') for x in e], rng),
             'jd_agree_with_judge': AP.boot([lab(items[i], 'event', X[i]['event']) == items[i]['judge']['direction'] for i in jd if i in X], rng)}
        at = {}
        for name, ids in (('all', am), *((s, [i for i in am if items[i]['slot'] == s]) for s in ('direction', 'side', 'manner'))):
            v = L(ids, 'attr'); w = L(ids, 'overall'); wd = [x for x in w if x in ('EW', 'CO')]
            at[name] = {'attr_EW_only': np.mean([x == 'EW' for x in v]), 'attr_CO_only': np.mean([x == 'CO' for x in v]), 'attr_both': np.mean([x == 'both' for x in v]),
                        'attr_neither': np.mean([x == 'neither' for x in v]), 'attr_EW_only_minus_CO_only': AP.boot([(x == 'EW') - (x == 'CO') for x in v], rng),
                        'overall_EW_share_of_decided': AP.boot([x == 'EW' for x in wd], rng), 'overall_similar': np.mean([x == 'similar' for x in w]), 'n': len(v)}
        d['attr'] = at
        ctrl = sel('ATTR_CTRL'); d['attr_controls_correct'] = f"{sum(X[i]['attr'] == items[i]['correct_side'] for i in ctrl if i in X)}/{sum(i in X for i in ctrl)}"
        out['raters'][p] = d
    agr = {}
    for p, q in combinations(sorted(R), 2):
        def same(ids, k):
            c = [i for i in ids if i in R[p] and i in R[q]]
            return {'agree': float(np.mean([lab(items[i], k, R[p][i][k]) == lab(items[i], k, R[q][i][k]) for i in c])), 'n': len(c)}
        agr[f'{p} vs {q}'] = {'pair_random_overall': same(rnd, 'overall'), 'pair_random_event': same(rnd, 'event'), 'pair_jd_event': same(jd, 'event'),
                              'attr_overall': same(am, 'overall'), 'attr_attr': same(am, 'attr')}
    out['pairwise_agreement'] = agr
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'per_rater.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, default=lambda x: round(float(x), 3))[:6000])


if __name__ == '__main__':
    sys.exit(main())
