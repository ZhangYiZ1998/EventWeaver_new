"""Scoring of the generation comparison (CMDM without vs with EventWeaver), as reported in the paper appendix.

Inputs are the internal manifests written when the rating bundles were built (they map the blind A/B sides to methods)
and the raters' result files; neither is distributed (only the scoring code is released). Three bundles are read:
  --full-*    the full bundle (whole-caption pairs, Judge-discordant pairs, attribute items, controls), one result per rater
  --attr-*    the attribute-only bundle answered by the first rater
  --legacy-*  the earlier round answered by the first rater (its kept whole-caption pairs count as that rater's answers)
Hard checks (exit code 2, no readings): acceptance file sha and version as recorded at bundle time; both bundles built
from the same item file; each result belongs to its bundle, has only main items of the recorded version, one record per
item, complete and valid answers, no repeated participant; the legacy result is the one used when items were selected.
Readings (acceptance_pairs_v2_1): raters whose identical-video controls are not rated equal in more than 30% are
excluded; each item takes the majority label (>= 2 kept raters choosing the same answer; with two raters this means
agreement of both), the unanimous label is reported as well; A / B are mapped to EventWeaver / caption-only by the item's
side; item bootstrap, 2000 resamples, seed 0; Gwet AC1. Attribute items: raters with fewer than 4 of 6 control items
correct are excluded. The preregistered reading requires >= 3 kept raters; --min-raters 2 gives the two-rater reading
reported in the paper (not preregistered).
usage: python -m experiments.human_study.score_pairs --full-internal .. --full-results .. --attr-internal ..
       --attr-results .. --legacy-internal .. --legacy-results .. --study-root DIR --out DIR [--min-raters 2]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from experiments.human_study import pair_stats as AP
from experiments.human_study import common as C


ACC_ATTR_QS = {'pairs_acceptance_v2': ('attr',), 'pairs_acceptance_v2_1': ('overall', 'attr')}   # questions of attribute items, by acceptance version


VALID = {'pair': {'overall': ('A', 'B', 'similar'), 'event': ('A', 'B', 'both', 'neither'), 'natural': ('similar', 'A_worse', 'B_worse')},
         'attr': None}   # filled in main() from the acceptance version


ATTR_OPTS = {'overall': ('A', 'B', 'similar'), 'attr': ('A', 'B', 'both', 'neither')}


RANDOM = ('E1', 'E2', 'E3')


ATTR_MAIN = {'ATTR_DIR': 'direction', 'ATTR_SIDE': 'side', 'ATTR_MANNER': 'manner'}


CTRL_MIN_CORRECT = 4


def fail(m):
    print(f'hard check failed: {m}', file=sys.stderr); sys.exit(2)


def load_results(I, paths, kinds, valid):
    """-> {participant_id: {item_id: answers}}; kinds = allowed item kinds; valid = questions and answer options per kind."""
    items = {it['item_id']: it for it in I['items'] if it['role'] == 'main' and it.get('kind', 'pair') in kinds}
    R = {}
    for p in paths:
        S = json.load(open(p))
        if S.get('study_version') != I['study_version'] or S.get('manifest_sha256') != I['public_manifest_sha256']:
            fail(f'{p} does not belong to bundle {I["study_version"]}')
        if S['participant_id'] in R:
            fail(f'repeated participant {S["participant_id"]}')
        got = {}
        for r in S['records']:
            it = items.get(r['item_id'])
            if it is None or r['item_version'] != it['item_version'] or r['item_id'] in got:
                fail(f"{p}: {r['item_id']} is not a main item / has another version / is repeated")
            V = valid[it.get('kind', 'pair')]
            if set(r['answers']) != set(V) or any(r['answers'][q] not in V[q] for q in V):
                fail(f"{p}: {r['item_id']} has incomplete or invalid answers {r['answers']}")
            got[r['item_id']] = r['answers']
        R[S['participant_id']] = got
    return R


def to_attr(it, v):
    return ('EW' if v == it['ew_side'] else 'CO') if v in ('A', 'B') else v


def majority(vals, n_all):
    c = Counter(vals); top, n = c.most_common(1)[0]
    return (top if n >= 2 else 'undetermined'), (top if n == n_all else 'undetermined')


def pair_readings(R, keep, items, rng):
    lab = {}
    for i, it in items.items():
        if it['stratum'] == 'CATCH':
            continue
        ans = [R[p][i] for p in keep if i in R[p]]
        if len(ans) < 2:
            continue
        L = {}
        for q in VALID['pair']:
            L[q], L[q + '_all'] = majority([AP.to_arm(it, x[q]) for x in ans], len(ans))
        lab[i] = L
    sel = lambda names: [i for i in lab if items[i]['stratum'] in names]

    def readings(ids, sfx=''):
        o = {}
        for q in ('overall', 'natural'):
            v = [lab[i][q + sfx] for i in ids]; dec = [x for x in v if x in ('EW', 'CO')]
            o[q] = {'EW': AP.boot([x == 'EW' for x in v], rng), 'CO': AP.boot([x == 'CO' for x in v], rng),
                    'similar': AP.boot([x == 'similar' for x in v], rng), 'undetermined': sum(x == 'undetermined' for x in v),
                    'EW_minus_CO': AP.boot([(x == 'EW') - (x == 'CO') for x in v], rng), 'EW_share_of_decided': AP.boot([x == 'EW' for x in dec], rng)}
        v = [lab[i]['event' + sfx] for i in ids]
        o['event'] = {k: AP.boot([x == k for x in v], rng) for k in ('EW', 'CO', 'both', 'neither')}
        o['event']['EW_only_minus_CO_only'] = AP.boot([(x == 'EW') - (x == 'CO') for x in v], rng)
        o['event']['undetermined'] = sum(x == 'undetermined' for x in v)
        return o
    res = {'n_raters': len(keep), 'random': {s: readings(sel((s,))) for s in RANDOM}}
    res['random']['pooled'] = readings(sel(RANDOM)); res['random']['pooled_unanimous'] = readings(sel(RANDOM), '_all')
    jd = {}
    for name, want in (('JD_EW', 'EW'), ('JD_CO', 'CO')):
        ids = sel((name,)); opp = 'CO' if want == 'EW' else 'EW'
        jd[name] = {'agree': AP.boot([lab[i]['event'] == want for i in ids], rng), 'agree_unanimous': AP.boot([lab[i]['event_all'] == want for i in ids], rng),
                    'opposite': AP.boot([lab[i]['event'] == opp for i in ids], rng), 'both': AP.boot([lab[i]['event'] == 'both' for i in ids], rng),
                    'neither': AP.boot([lab[i]['event'] == 'neither' for i in ids], rng), 'undetermined': sum(lab[i]['event'] == 'undetermined' for i in ids),
                    'overall_reported_only': readings(ids)['overall']}
    ids = sel(('JD_EW', 'JD_CO'))
    jd['pooled_agree'] = AP.boot([lab[i]['event'] == items[i]['judge']['direction'] for i in ids], rng)
    res['judge_discordant'] = jd
    per = [[int(AP.to_arm(items[i], R[p][i]['overall']) == 'EW') for p in keep if i in R[p]] for i in lab]
    per = [d for d in per if len(d) >= 2]
    res['agreement'] = {'overall_choose_EW_ac1': AP.ac1(per), 'n_items': len(per)}
    return res


def attr_readings(R, keep, items, rng):
    qs = list(VALID['attr']); lab = {}
    for i, it in items.items():
        if it['stratum'] not in ATTR_MAIN:
            continue
        ans = [R[p][i] for p in keep if i in R[p]]
        if len(ans) < 2:
            continue
        lab[i] = {q: majority([to_attr(it, x[q]) if q == 'attr' else AP.to_arm(it, x[q]) for x in ans], len(ans)) for q in qs}

    def readings(ids, k=0):
        v = [lab[i]['attr'][k] for i in ids]
        o = {x: AP.boot([y == x for y in v], rng) for x in ('EW', 'CO', 'both', 'neither')}
        o['EW_only_minus_CO_only'] = AP.boot([(y == 'EW') - (y == 'CO') for y in v], rng)
        o['EW_match'] = AP.boot([y in ('EW', 'both') for y in v], rng); o['CO_match'] = AP.boot([y in ('CO', 'both') for y in v], rng)
        o['undetermined'] = sum(y == 'undetermined' for y in v)
        out = {'attr': o}
        if 'overall' in qs:
            w = [lab[i]['overall'][k] for i in ids]; dec = [y for y in w if y in ('EW', 'CO')]
            out['overall'] = {'EW': AP.boot([y == 'EW' for y in w], rng), 'CO': AP.boot([y == 'CO' for y in w], rng), 'similar': AP.boot([y == 'similar' for y in w], rng),
                              'EW_minus_CO': AP.boot([(y == 'EW') - (y == 'CO') for y in w], rng), 'EW_share_of_decided': AP.boot([y == 'EW' for y in dec], rng),
                              'undetermined': sum(y == 'undetermined' for y in w)}
        return out
    ids = list(lab)
    res = {'n_raters': len(keep), 'questions': qs, 'pooled': readings(ids), 'pooled_unanimous': readings(ids, 1),
           'by_slot': {s: readings([i for i in ids if items[i]['slot'] == s]) for s in ('direction', 'side', 'manner')}}
    per = [[int(to_attr(items[i], R[p][i]['attr']) == 'EW') for p in keep if i in R[p]] for i in ids]
    res['agreement'] = {'attr_EW_only_ac1': AP.ac1([d for d in per if len(d) >= 2]), 'n_items': len(per)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full-internal', type=Path, required=True); ap.add_argument('--full-results', type=Path, nargs='*', default=[])
    ap.add_argument('--attr-internal', type=Path, required=True); ap.add_argument('--attr-results', type=Path, nargs='*', default=[])
    ap.add_argument('--legacy-internal', type=Path, required=True); ap.add_argument('--legacy-results', type=Path, nargs='*', default=[])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--min-raters', type=int, default=3, help='preregistered = 3; < 3 gives a reading that was not preregistered (a majority still needs >= 2 raters choosing the same answer, i.e. agreement of both with two raters)')
    ap.add_argument('--study-root', type=Path, required=True, help='directory against which the item file resolves the legacy bundle path')
    a = ap.parse_args()
    IF, IA, IL = (json.load(open(p)) for p in (a.full_internal, a.attr_internal, a.legacy_internal))
    vers = set()
    for I in (IF, IA):
        acc = Path(I['acceptance']['path'])
        if C.sha256(acc) != I['acceptance']['sha256'] or json.load(open(acc))['version'] not in ACC_ATTR_QS:
            fail(f'{I["study_version"]}: acceptance file differs from bundle time / unknown version')
        vers.add(json.load(open(acc))['version'])
    if len(vers) != 1:
        fail('the two bundles have different acceptance versions')
    ACC_VERSION = vers.pop(); VALID['attr'] = {q: ATTR_OPTS[q] for q in ACC_ATTR_QS[ACC_VERSION]}
    if IF['items_source_sha256'] != IA['items_source_sha256'] or IF['subset'] != 'full' or IA['subset'] != 'attr':
        fail('the full and attribute-only bundles do not come from the same item file / wrong subset')
    items = {it['item_id']: it for it in IF['items'] if it['role'] == 'main'}
    items_src = a.full_internal.parent / 'items_internal.json'          # the item file sits next to the internal manifest
    if C.sha256(items_src) != IF['items_source_sha256']:
        fail('item file differs from bundle time')
    run_items = json.load(open(items_src))
    if a.legacy_internal.resolve() != (a.study_root / run_items['design']['source_v3']['internal']).resolve():
        fail('--legacy-internal is not the legacy bundle named in the item design')
    if len(a.legacy_results) > 1 or len(a.attr_results) > 1:
        fail('the first rater has exactly one legacy result and one attribute-only result')
    if a.legacy_results and C.sha256(a.legacy_results[0]) != run_items['rater1_result_sha256']:
        fail('the legacy result is not the one used when items were selected')
    RF = load_results(IF, a.full_results, {'pair', 'attr'}, VALID)
    RA = load_results(IA, a.attr_results, {'attr'}, VALID)
    legacy_valid = {'pair': {**VALID['pair']}}
    RL = load_results(IL, a.legacy_results, {'pair'}, legacy_valid)
    r1 = (next(iter(RL)) if RL else None) or (next(iter(RA)) if RA else None)
    if set(RF) & (set(RL) | set(RA)):
        fail('a full-bundle rater has the id of the first rater')
    pair_items = {i: it for i, it in items.items() if it['kind'] == 'pair'}
    attr_items = {i: it for i, it in items.items() if it['kind'] == 'attr'}
    # ---- pair items ----
    RP = {p: {i: x for i, x in R.items() if i in pair_items} for p, R in RF.items()}
    if RL:
        RP['R1:' + next(iter(RL))] = {i: x for i, x in next(iter(RL.values())).items() if i in pair_items}   # only items kept in this bundle
    catch = [i for i, it in pair_items.items() if it['stratum'] == 'CATCH']
    crate = {p: sum(RP[p][i]['overall'] in ('A', 'B') for i in catch if i in RP[p]) / max(1, sum(i in RP[p] for i in catch)) for p in RP}
    keepP = sorted(p for p in RP if crate[p] <= 0.30)
    rng = np.random.default_rng(AP.SEED)
    res = {'acceptance_version': ACC_VERSION, 'r1': r1, 'pair': {'raters': sorted(RP), 'catch_nontie_rate': crate, 'raters_kept': keepP}}
    res['pair']['primary'] = pair_readings(RP, keepP, pair_items, rng) if len(keepP) >= a.min_raters else 'insufficient'
    noR1 = [p for p in keepP if not p.startswith('R1:')]
    res['pair']['sensitivity_without_R1'] = pair_readings(RP, noR1, pair_items, rng) if len(noR1) >= 2 else 'insufficient'
    # ---- attribute items ----
    RT = {p: {i: x for i, x in R.items() if i in attr_items} for p, R in RF.items()}
    if RA:
        RT['R1:' + (next(iter(RL)) if RL else next(iter(RA)))] = next(iter(RA.values()))
    ctrl = {i: it for i, it in attr_items.items() if it['stratum'] == 'ATTR_CTRL'}
    cc = {p: {'correct': sum(RT[p][i]['attr'] == it['correct_side'] for i, it in ctrl.items() if i in RT[p]), 'answered': sum(i in RT[p] for i in ctrl)} for p in RT}
    keepA = sorted(p for p in RT if cc[p]['correct'] >= CTRL_MIN_CORRECT)
    ctrl_slot = {s: {p: [RT[p][i]['attr'] == it['correct_side'] for i, it in ctrl.items() if it['slot'] == s and i in RT[p]] for p in RT} for s in ('direction', 'side', 'manner')}
    ctrl_overall = {p: sum(RT[p][i].get('overall') == it['correct_side'] for i, it in ctrl.items() if i in RT[p]) for p in RT} if 'overall' in VALID['attr'] else None
    res['attr'] = {'raters': sorted(RT), 'control_correct': cc, 'control_correct_by_slot': ctrl_slot, 'control_overall_correct': ctrl_overall, 'raters_kept': keepA}
    res['attr']['primary'] = attr_readings(RT, keepA, attr_items, rng) if len(keepA) >= a.min_raters else 'insufficient'
    res['verdict'] = {'pair': 'measured' if isinstance(res['pair']['primary'], dict) else 'insufficient',
                      'attr': 'measured' if isinstance(res['attr']['primary'], dict) else 'insufficient'}
    res['inputs'] = {k: [str(x) for x in v] if isinstance(v, list) else str(v) for k, v in vars(a).items()}
    a.out.mkdir(parents=True, exist_ok=True)
    if a.min_raters < 3:
        res['not_preregistered_reading'] = f'min_raters={a.min_raters} (preregistration requires >= 3); a majority still needs >= 2 raters choosing the same answer'
    (a.out / f'pairs_analysis_min{a.min_raters}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    brief = {'verdict': res['verdict'], 'pair_kept': keepP, 'attr_kept': keepA}
    if res['verdict']['attr'] == 'measured':
        brief['attr_EW_only_minus_CO_only'] = res['attr']['primary']['pooled']['attr']['EW_only_minus_CO_only']['value']
    if res['verdict']['pair'] == 'measured':
        brief['pair_overall_EW_share_of_decided'] = res['pair']['primary']['random']['pooled']['overall']['EW_share_of_decided']['value']
    print(json.dumps(brief, ensure_ascii=False))


if __name__ == '__main__':
    main()
