"""Scoring of the human check of extracted event windows, as reported in the paper appendix.

Inputs are the internal manifest written when the rating bundle was built and the raters' result files (not distributed).
Hard checks (exit code 2, no readings): acceptance file sha as recorded at bundle time; each result belongs to the
bundle; main items of the recorded version only; no repeated participant; one record per item; valid answers; the
attribute question appears exactly when the protocol asks for it.
Protocol acceptance_v5: main question full / part / missed / not_in_clip / cant_tell; usable = full|part (primary),
strict = full, in_clip = full|part|missed; the attribute question appears for full|part; raters claiming the action in
more than 30% of control items (action absent) are excluded. Merge with the earlier round (legacy_merge_v4b): only the
binary usable label is merged (earlier framed -> 1, off / absent -> 0, cant_tell unsupported); an item is 1 if more than
half of all raters support it. acceptance_v4 (earlier round): framed / off / absent / cant_tell.
Both: majority label per item (>= 2 kept raters), unanimous label reported as well; bootstrap over source motions, 2000
resamples, seed 0; Gwet AC1. The preregistered reading requires >= 3 kept raters; --min-raters 2 gives the two-rater
reading reported in the paper (not preregistered). Per-rater answer distributions and the raw agreement are added.
usage: python -m experiments.human_study.score_boundary --internal .. --results r1.json r2.json --out DIR
       [--legacy-internal .. --legacy-results ..] [--min-raters 2]
"""
import argparse
import json
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.human_study import common as C


NB, SEED = 2000, 0


ATTR_ANS = ('consistent', 'opposite', 'cant_tell')


TEST_RELIABILITY = {'ok': 5108, 'unreliable': 2619}          # test-split events of reliable / unreliable heads (unknown: 440, excluded)


MAIN_ANS = ('framed', 'off', 'absent', 'cant_tell')


PRESENT = ('framed', 'off')


CFG = {
    'humanval_acceptance_v4': {
        'main': MAIN_ANS, 'attr_on': PRESENT, 'catch_claim': PRESENT,
        'classes': {'present': PRESENT, 'framed': ('framed',)},
        'attr_denom': 'present', 'agree': ('present', 'framed'), 'out': 'analysis_v4.json'},
    'humanval_acceptance_v5': {
        'main': ('full', 'part', 'missed', 'not_in_clip', 'cant_tell'), 'attr_on': ('full', 'part'), 'catch_claim': ('full', 'part', 'missed'),
        'classes': {'usable': ('full', 'part'), 'strict': ('full',), 'in_clip': ('full', 'part', 'missed'), 'not_in_clip': ('not_in_clip',)},
        'attr_denom': 'usable', 'agree': ('usable', 'strict'), 'out': 'analysis_v5.json'},
}


LEGACY_V4B_USABLE = {'framed': 1, 'off': 0, 'absent': 0, 'cant_tell': None}


def fail(msg):
    print(f'hard check failed: {msg}', file=sys.stderr); sys.exit(2)


def need_attr(it, ans, cfg=CFG['humanval_acceptance_v4']):
    return bool(it['attr']) and ans in cfg['attr_on']


def load(internal, results, acceptance, versions=('humanval_acceptance_v4',)):
    I = json.load(open(internal))
    acceptance = acceptance or Path(I['acceptance']['path'])
    if C.sha256(acceptance) != I['acceptance']['sha256']:
        fail('acceptance file differs from the one recorded at bundle time (sha mismatch)')
    acc = I['acceptance']['content']
    if acc['version'] not in versions:
        fail(f"the bundle uses acceptance {acc['version']}, this call only scores {versions}")
    cfg = CFG[acc['version']]
    items = {it['item_id']: it for it in I['items'] if it['role'] == 'main'}
    R, seen = {}, set()
    for p in results:
        S = json.load(open(p))
        if S.get('study_version') != I['study_version'] or S.get('manifest_sha256') != I['public_manifest_sha256']:
            fail(f'{p} does not belong to this bundle')
        pid = S['participant_id']
        if pid in seen:
            fail(f'participant {pid} appears twice')
        seen.add(pid); got = {}
        for r in S['records']:
            it = items.get(r['item_id'])
            if it is None or r['item_version'] != it['item_version']:
                fail(f"{p}: {r['item_id']} is not a main item or has another version")
            if r['item_id'] in got:
                fail(f"{p}: {r['item_id']} is repeated")
            if r['answer'] not in cfg['main']:
                fail(f"{p}: unknown answer {r['answer']!r}")
            aa = r.get('answer_attr')
            if need_attr(it, r['answer'], cfg) != (aa is not None) or (aa is not None and aa not in ATTR_ANS):
                fail(f"{p}: {r['item_id']} attribute answer does not match the main answer ({r['answer']}, {aa!r})")
            got[r['item_id']] = (r['answer'], aa)
        R[pid] = got
    return I, acc, items, R


def boot(vals_by_cluster, rng):
    keys = sorted(vals_by_cluster)
    if not keys:
        return {'value': None, 'ci95': None, 'n_items': 0}
    v = np.array([np.mean(vals_by_cluster[k]) for k in keys]); w = np.array([len(vals_by_cluster[k]) for k in keys])
    bs = []
    for _ in range(NB):
        idx = rng.integers(0, len(keys), len(keys)); bs.append(np.sum(v[idx] * w[idx]) / np.sum(w[idx]))
    allv = [x for k in keys for x in vals_by_cluster[k]]
    return {'value': float(np.mean(allv)), 'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], 'n_items': len(allv)}


def ac1(per_item):
    """Binary Gwet AC1; per_item = one list of 0/1 labels per item (>= 2 labels)."""
    P, ny, n = [], 0, 0
    for lab in per_item:
        k = len(lab); y = sum(lab); m = k - y
        P.append((y * (y - 1) + m * (m - 1)) / (k * (k - 1))); ny += y; n += k
    if not P:
        return None
    pa = float(np.mean(P)); pi = ny / n; pe = 2 * pi * (1 - pi)
    return (pa - pe) / (1 - pe) if pe < 1 else None


def analyze(I, acc, items, R, object_verbs, legacy=None, min_raters=3):
    cfg = CFG[acc['version']]; CL = cfg['classes']; V5 = acc['version'] == 'humanval_acceptance_v5'
    rng = np.random.default_rng(SEED)
    catch = [i for i, it in items.items() if it['stratum'] == 'CATCH']
    catch_rate = {p: sum(R[p][i][0] in cfg['catch_claim'] for i in catch if i in R[p]) / max(1, sum(i in R[p] for i in catch)) for p in R}
    keep = sorted(p for p in R if catch_rate[p] <= 0.30)
    res = {'acceptance_version': acc['version'], 'n_raters': len(R), ('catch_claim_rate' if V5 else 'catch_present_rate'): catch_rate,
           'raters_kept': keep, 'raters_excluded': sorted(set(R) - set(keep))}
    S = lambda *names: [i for i, it in items.items() if it['stratum'] in names]
    ok, un = S('OK'), S('UNREL')
    if V5 and legacy is not None:
        res['legacy_merge_v4b'] = legacy_merge(items, R, keep, legacy, rng, S)
    if len(keep) < min_raters:
        res['verdict'] = 'insufficient'; res['reason'] = f'fewer than {min_raters} raters left after exclusion'; return res
    lab = {}
    for i, it in items.items():
        if it['stratum'] == 'CATCH':
            continue
        ans = [R[p][i] for p in keep if i in R[p]]
        if len(ans) < 2:
            continue
        mains = [a for a, _ in ans]
        attrs = [b for _, b in ans if b is not None]
        nc, no = sum(b == 'consistent' for b in attrs), sum(b == 'opposite' for b in attrs)
        L = {}
        for k, members in CL.items():
            L[k] = sum(a in members for a in mains) >= 2; L[k + '_all'] = all(a in members for a in mains)
        L['attr'] = ('consistent' if nc >= 2 else 'opposite' if no >= 2 else 'undetermined') if it['attr'] else None
        L['attr_all'] = (('consistent' if nc == len(attrs) else 'opposite' if no == len(attrs) else 'undetermined')
                         if it['attr'] and len(attrs) == len(mains) else None)
        L['n_raters'] = len(ans); lab[i] = L
    res['items_labeled'] = len(lab)

    def rate(sel, key):
        byc = defaultdict(list)
        for i in sel:
            if i in lab:
                byc[items[i]['cluster']].append(float(lab[i][key]))
        return boot(byc, rng)

    def diff(sa, sb, key):
        A = [float(lab[i][key]) for i in sa if i in lab]; B = [float(lab[i][key]) for i in sb if i in lab]
        if not A or not B:
            return None
        bs = [np.mean(rng.choice(A, len(A))) - np.mean(rng.choice(B, len(B))) for _ in range(NB)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {'diff': float(np.mean(A) - np.mean(B)), 'ci95': [lo, hi], 'contains_0': bool(lo <= 0 <= hi), 'n': [len(A), len(B)]}

    keys = [k for c in CL for k in (c, c + '_all')]
    res['main'] = {s: {k: rate(sel, k) for k in keys}
                   for s, sel in (('OK', ok), ('UNREL', un), ('SIDE', S('SIDE')), ('DIR', S('DIR')),
                                  ('DECOY_OK', S('DECOY_OK')), ('DECOY_UNREL', S('DECOY_UNREL')))}
    res['ok_minus_unrel'] = {k: diff(ok, un, k) for k in CL}
    w_ok = TEST_RELIABILITY['ok'] / sum(TEST_RELIABILITY.values())
    res['reliability_weighted'] = {k: (w_ok * res['main']['OK'][k]['value'] + (1 - w_ok) * res['main']['UNREL'][k]['value']) for k in keys}
    res['reliability_weighted']['weights'] = {'ok': w_ok, 'unreliable': 1 - w_ok, 'note': 'test split ok : unreliable = 5108 : 2619; unknown (0.054) is out of scope'}
    dec = lambda k: {'ok': diff(ok, S('DECOY_OK'), k), 'unrel': diff(un, S('DECOY_UNREL'), k), 'pooled': diff(ok + un, S('DECOY_OK', 'DECOY_UNREL'), k)}
    res['decoy_sensitivity'] = {'strict': dec('strict'), 'usable': dec('usable')} if V5 else dec('framed')

    def attr_rate(sel, want, key='attr'):
        sel = [i for i in sel if i in lab and lab[i][cfg['attr_denom']] and items[i]['attr']]
        byc = defaultdict(list)
        for i in sel:
            byc[items[i]['cluster']].append(float(lab[i][key] == want))
        out = boot(byc, rng); out['undetermined'] = sum(lab[i][key] == 'undetermined' for i in sel); return out
    side_items = [i for i, it in items.items() if it['attr'] == 'side' and it['stratum'] in ('OK', 'UNREL', 'SIDE')]
    dir_v = [i for i, it in items.items() if it['attr'] == 'dir' and it['dir_status'] == 'verified' and it['stratum'] in ('OK', 'UNREL', 'DIR')]
    dir_c = [i for i, it in items.items() if it['attr'] == 'dir' and it['dir_status'] == 'corrected' and it['stratum'] in ('OK', 'UNREL', 'DIR')]
    res['attr'] = {'side_consistent': attr_rate(side_items, 'consistent'), 'side_consistent_all': attr_rate(side_items, 'consistent', 'attr_all'),
                   'dir_verified_consistent': attr_rate(dir_v, 'consistent'), 'dir_verified_consistent_all': attr_rate(dir_v, 'consistent', 'attr_all'),
                   'dir_corrected_opposite': attr_rate(dir_c, 'opposite'), 'dir_corrected_opposite_all': attr_rate(dir_c, 'opposite', 'attr_all'),
                   'note': f"denominator = attribute items whose majority main label is {cfg['attr_denom']}; verified: consistent share = human "
                           'precision of the kinematic rule\'s agree verdicts; corrected: opposite share = human precision of its contradict verdicts '
                           '(training used the caption direction)'}

    def ac1_of(members):
        per = []
        for i, it in items.items():
            if it['stratum'] == 'CATCH':
                continue
            d = [int(R[p][i][0] in members) for p in keep if i in R[p] and R[p][i][0] != 'cant_tell']
            if len(d) >= 2:
                per.append(d)
        return {'gwet_ac1': ac1(per), 'n_items': len(per)}
    res['agreement'] = {k: ac1_of(CL[k]) for k in cfg['agree']}
    obj = set(object_verbs['explicit'])
    sec = {}
    for name, f in (('low_confidence', lambda it: it['low_confidence']), ('not_low_confidence', lambda it: not it['low_confidence']),
                    ('object_verb', lambda it: it['head'] in obj), ('non_object_verb', lambda it: it['head'] not in obj)):
        sel = [i for i in ok + un if f(items[i])]
        sec[name] = {k: rate(sel, k) for k in CL}
    for wk in ('anchor', 'flat_hull', 'repeat_hull'):
        sel = [i for i in ok + un if items[i]['window_kind'] == wk]
        sec[f'window_kind_{wk}'] = {k: rate(sel, k) for k in CL}
    res['secondary'] = sec
    res['answer_distribution'] = dict(Counter(R[p][i][0] for p in keep for i in items if i in R[p] and items[i]['stratum'] != 'CATCH'))
    res['min_items_for_reading'] = acc['min_items_for_reading']
    res['verdict'] = 'measured'
    return res


def legacy_merge(items, R, keep, legacy, rng, S):
    """acceptance_v5.legacy_merge_v4b: kept raters of this round + raters of the earlier round, merged on the binary usable
    label only; an item is 1 when more than half of all raters support it."""
    LI, LR = legacy
    lit = {it['item_id']: it for it in LI['items'] if it['role'] == 'main'}
    if set(lit) != set(items) or any(lit[i]['event_id'] != items[i]['event_id'] or lit[i]['shown_window'] != items[i]['shown_window'] for i in items):
        fail('the earlier bundle does not match this bundle (item id / event / highlighted window)')
    lcatch = {p: sum(LR[p][i][0] in PRESENT for i in S('CATCH')) / len(S('CATCH')) for p in LR}
    lkeep = sorted(p for p in LR if lcatch[p] <= 0.30)
    out = {'legacy_raters': sorted(LR), 'legacy_catch_present_rate': lcatch, 'legacy_kept': lkeep, 'new_kept': keep,
           'rule': 'usable: this round full|part = 1, missed|not_in_clip = 0; earlier round framed = 1, off|absent = 0; cant_tell does not support; 1 when more than half of all raters support'}
    n_tot = len(keep) + len(lkeep); out['n_raters_merged'] = n_tot
    if n_tot < 3:
        out['verdict'] = 'insufficient'; return out
    lab = {}
    for i in items:
        if items[i]['stratum'] == 'CATCH':
            continue
        votes = [int(R[p][i][0] in ('full', 'part')) for p in keep if i in R[p]] + [int(LEGACY_V4B_USABLE[LR[p][i][0]] == 1) for p in lkeep if i in LR[p]]
        lab[i] = sum(votes) * 2 > n_tot
    def rate(sel):
        byc = defaultdict(list)
        for i in sel:
            byc[items[i]['cluster']].append(float(lab[i]))
        return boot(byc, rng)
    out['usable'] = {s: rate(S(s)) for s in ('OK', 'UNREL', 'SIDE', 'DIR', 'DECOY_OK', 'DECOY_UNREL')}
    w_ok = TEST_RELIABILITY['ok'] / sum(TEST_RELIABILITY.values())
    out['usable_reliability_weighted'] = w_ok * out['usable']['OK']['value'] + (1 - w_ok) * out['usable']['UNREL']['value']
    out['verdict'] = 'measured'
    return out


def per_rater_readings(items, R):
    """Each rater's own main-answer distribution and per-stratum rates, and the raw agreement of all raters."""
    per = {}
    for p, X in R.items():
        d = {'main_answer_distribution': dict(Counter(X[i][0] for i in X if items[i]['stratum'] != 'CATCH'))}
        for st in ('OK', 'UNREL', 'SIDE', 'DIR', 'DECOY_OK', 'DECOY_UNREL', 'CATCH'):
            v = [X[i][0] for i in X if items[i]['stratum'] == st]
            d[st] = {'usable': float(np.mean([x in ('full', 'part') for x in v])), 'strict': float(np.mean([x == 'full' for x in v])),
                     'not_in_clip': float(np.mean([x == 'not_in_clip' for x in v])), 'n': len(v)}
        per[p] = d
    ps = sorted(R); common = [i for i in items if all(i in R[p] for p in ps) and items[i]['stratum'] != 'CATCH']
    agreement = {'main_5way': float(np.mean([len({R[p][i][0] for p in ps}) == 1 for i in common])),
                 'usable': float(np.mean([len({R[p][i][0] in ('full', 'part') for p in ps}) == 1 for i in common])), 'n': len(common)}
    return per, agreement


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--internal', type=Path, required=True); ap.add_argument('--results', type=Path, nargs='+', required=True)
    ap.add_argument('--acceptance', type=Path, default=None, help='default: the acceptance file recorded in the internal manifest')
    ap.add_argument('--object-verbs', type=Path, default=Path(__file__).resolve().parent / 'object_verbs.json')
    ap.add_argument('--legacy-internal', type=Path, default=None); ap.add_argument('--legacy-results', type=Path, nargs='*', default=None)
    ap.add_argument('--min-raters', type=int, default=3, help='preregistered = 3; < 3 gives a reading that was not preregistered')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    I, acc, items, R = load(a.internal, a.results, a.acceptance, versions=tuple(CFG))
    legacy = None
    if a.legacy_results:
        if acc['version'] != 'humanval_acceptance_v5' or a.legacy_internal is None:
            fail('merging an earlier round is defined for acceptance_v5 bundles only and needs --legacy-internal')
        LI, _, _, LR = load(a.legacy_internal, a.legacy_results, None, versions=('humanval_acceptance_v4',))
        if LI['study_version'] != 'hv_boundary_mesh_v4b':
            fail(f"the preregistration only allows merging hv_boundary_mesh_v4b, got {LI['study_version']}")
        legacy = (LI, LR)
    res = analyze(I, acc, items, R, json.loads(a.object_verbs.read_text()), legacy, min_raters=a.min_raters)
    res['per_rater'], res['pairwise_raw_agreement'] = per_rater_readings(items, R)
    if a.min_raters < 3:
        res['not_preregistered_reading'] = f'min_raters={a.min_raters} (preregistration requires >= 3); a majority still needs >= 2 raters choosing the same answer'
    res['inputs'] = {k: [str(x) for x in v] if isinstance(v, list) else str(v) for k, v in vars(a).items()}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f'boundary_analysis_min{a.min_raters}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    brief = {'verdict': res['verdict'], 'kept': res.get('raters_kept'), 'agreement_raw': res['pairwise_raw_agreement']}
    print(json.dumps(brief, ensure_ascii=False))


if __name__ == '__main__':
    main()
