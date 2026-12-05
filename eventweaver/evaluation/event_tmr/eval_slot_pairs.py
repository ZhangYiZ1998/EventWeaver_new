"""Subset of the paper's eval_slot_pairs.py used by event-level TMR scoring: CORE, MANNER_POLE, MANNER_RX, ONE_TOKEN_MIN, OPP_OF, boot_pairs, eligible, manner_pole, pair_up, score_pairs."""

from __future__ import annotations
import collections
import json
import re
import numpy as np
from eventweaver.evaluation.event_tmr import e1_negative_census as C


CORE = ('direction', 'body_parts', 'side')


MANNER_POLE = {'slow': {'slowly', 'slow'}, 'quick': {'quickly', 'quick', 'fast', 'rapidly'}}


MANNER_RX = {'slow': r'\bslow(ly)?\b', 'quick': r'\b(quick(ly)?|fast|rapid(ly)?)\b'}


OPP_OF = {'manner': {'slow': 'quick', 'quick': 'slow'}}


def manner_pole(sl):
    words = set()
    for m in (sl.get('manner') or []) if isinstance(sl.get('manner'), list) else [sl.get('manner')]:
        words.update(re.findall(r'[a-z]+', str(m or '').lower()))
    poles = [k for k, ws in MANNER_POLE.items() if words & ws]
    return poles[0] if len(poles) == 1 else None


ONE_TOKEN_MIN = 20          # below this number of pairs the "differs by one word" subset is not reported (too few)


def eligible(rows, slot):
    """Whether this slot can be one end of a pair: it has an opposite value, its word is in the text, and the kinematics agree with the original value."""
    out = {}
    for i, c in enumerate(rows):
        sl = c['slots']; txt = c['local_text'] or ''
        if slot == 'manner':
            v = manner_pole(sl)
            if v is None or not re.search(MANNER_RX[v], txt, re.I) or re.search(MANNER_RX[OPP_OF['manner'][v]], txt, re.I):
                continue
            out[i] = v
            continue
        v = sl.get(slot)
        if v not in C.OPP:
            continue
        if slot == 'direction':
            if c.get('window_kind') == 'flat_hull':      # whole-sequence windows are not direction-evaluated (older libraries lack the field)
                continue
            if not re.search(C.WORDS[v], txt, re.I):
                continue
            if C.MIX.search(txt) or re.search(C.WORDS[C.OPP[v]], txt, re.I):
                continue
            p = C.load(c)
            rule, ok = C.kin_direction(p, c['verb'], v, C.acting_parts(sl))
            if rule == 'none' or ok is not True:
                continue
        else:                                    # side
            if not re.search(r'\b' + v + r'\b', txt, re.I):
                continue
            if re.search(r'\b' + C.OPP[v] + r'\b', txt, re.I):
                continue
            act = C.acting_parts(sl)
            if len(act) != 1 or act[0] not in C.UPPER | C.LOWER:
                continue
            p = C.load(c)
            jl, jr = C.SIDE_J['upper' if act[0] in C.UPPER else 'lower']
            tl, tr = C.travel(p, jl), C.travel(p, jr)
            t_text, t_other = (tr, tl) if v == 'left' else (tl, tr)
            if max(tl, tr) < 1e-6 or max(tl, tr) < C.SIDE_RATIO * min(tl, tr) or t_text < t_other:
                continue
        out[i] = v
    return out


def pair_up(rows, elig, slot):
    """Greedy mutually exclusive pairing. Fixed order, independent of dict iteration order => reproducible."""
    grp = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, v in sorted(elig.items()):
        sl = rows[i]['slots']
        sig = tuple((k, json.dumps(sl.get(k), sort_keys=True)) for k in CORE if k != slot)
        grp[(rows[i]['verb'], sig)][v].append(i)
    pairs, used = [], set()
    for key in sorted(grp, key=str):
        byv = grp[key]
        for va in sorted(byv):
            vb = OPP_OF.get(slot, C.OPP).get(va)
            if vb not in byv or va > vb:          # each unordered pair once
                continue
            B = [j for j in byv[vb]]
            for i in byv[va]:
                if i in used:
                    continue
                m = next((j for j in B if j not in used and rows[j]['sample_id'] != rows[i]['sample_id']), None)
                if m is None:
                    break
                used.add(i); used.add(m); B.remove(m)
                pairs.append({'slot': slot, 'verb': key[0], 'i': i, 'j': m, 'vi': va, 'vj': vb,
                              'text_i': rows[i]['local_text'], 'text_j': rows[m]['local_text'],
                              'motion_i': rows[i]['sample_id'], 'motion_j': rows[m]['sample_id'],
                              'clip_i': rows[i]['clip_id'], 'clip_j': rows[m]['clip_id']})
    for p in pairs:
        a = (p['text_i'] or '').split(); b = (p['text_j'] or '').split()
        p['one_token'] = len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
    return pairs


def boot_pairs(vals, n_boot, seed):
    """Bootstrap with the pair as unit (pairs are disjoint => independent). vals: [n_pairs], one statistic per pair."""
    v = np.asarray(vals, dtype=np.float64)
    if len(v) == 0:
        return {'mean': None, 'n': 0, 'ci95': [None, None]}
    rng = np.random.default_rng(seed)
    bs = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
    bs.sort()
    return {'mean': float(v.mean()), 'n': int(len(v)),
            'ci95': [float(bs[int(0.025 * n_boot)]), float(bs[min(n_boot - 1, int(0.975 * n_boot))])]}


def score_pairs(me, te, pairs, rows, n_boot, seed, rng_seed=777):
    """Results of this bank on these pairs (with three controls). S = embedding dot product (both sides L2-normalised)."""
    rng = np.random.default_rng(rng_seed)
    n = me.shape[0]
    verb_of = [r['verb'] for r in rows]
    per_q, per_pair, per_verb = [], [], collections.defaultdict(list)
    sh_q, cv_q, ot_pair = [], [], []
    for p in pairs:
        i, j = p['i'], p['j']
        a = float(me[i] @ te[i]) > float(me[i] @ te[j])      # X_i should pick C_i
        b = float(me[j] @ te[j]) > float(me[j] @ te[i])      # X_j should pick C_j
        per_q += [float(a), float(b)]
        per_pair.append(float(a and b))
        per_verb[p['verb']] += [float(a), float(b)]
        if p['one_token']:
            ot_pair.append(float(a and b))
        # CTRL-shuffle: swap in an unrelated motion, candidate texts unchanged
        for q, (x, y) in ((i, (i, j)), (j, (j, i))):
            k = int(rng.integers(0, n))
            while k in (i, j):
                k = int(rng.integers(0, n))
            sh_q.append(float(float(me[k] @ te[x]) > float(me[k] @ te[y])))
        # CTRL-crossverb: the opposite candidate is replaced by a text of a **different verb**
        for q, same in ((i, i), (j, j)):
            k = int(rng.integers(0, n))
            tries = 0
            while (verb_of[k] == p['verb'] or k in (i, j)) and tries < 50:
                k = int(rng.integers(0, n)); tries += 1
            cv_q.append(float(float(me[q] @ te[same]) > float(me[q] @ te[k])))
    out = {'n_pairs': len(pairs), 'n_queries': len(per_q),
           'acc_query': boot_pairs(np.mean(np.asarray(per_q).reshape(-1, 2), axis=1), n_boot, seed),
           'acc_bidirectional': boot_pairs(per_pair, n_boot, seed + 1),
           'CTRL_shuffle_acc_query': boot_pairs(np.mean(np.asarray(sh_q).reshape(-1, 2), axis=1), n_boot, seed + 2),
           'CTRL_crossverb_acc_query': boot_pairs(np.mean(np.asarray(cv_q).reshape(-1, 2), axis=1), n_boot, seed + 3),
           'by_verb': {v: {'n_queries': len(x), 'acc': float(np.mean(x))}
                       for v, x in sorted(per_verb.items(), key=lambda kv: -len(kv[1]))}}
    out['ONE_TOKEN_acc_bidirectional'] = (boot_pairs(ot_pair, n_boot, seed + 4)
                                          if len(ot_pair) >= ONE_TOKEN_MIN else
                                          {'skipped_n': len(ot_pair), 'reason': f'<{ONE_TOKEN_MIN} pairs, too few samples'})
    # per-pair raw values: needed for **paired** comparisons between arms (independent per-arm CIs overlap heavily; much less power)
    out['_per_pair'] = {'query': np.mean(np.asarray(per_q).reshape(-1, 2), axis=1).tolist(),
                        'bidir': list(per_pair)}
    return out
