
from __future__ import annotations
import argparse
import hashlib
import json
import socket
import sys
import time
from pathlib import Path
import numpy as np
import torch
from eventweaver.evaluation.event_tmr import hev_common as HC
from eventweaver.evaluation.event_tmr import eval_slot_pairs as P
from eventweaver.evaluation.event_tmr import eval_a1_arms as E
from eventweaver.evaluation.event_tmr.train_event_eval141 import ClipSet
from eventweaver.evaluation.event_tmr.train_event_eval141 import batches
from eventweaver.evaluation.event_tmr.a1_slots_compat import legacy_slots
from eventweaver.evaluation.event_tmr.metrics import calculate_R_precision
from eventweaver.evaluation.event_tmr.metrics import calculate_diversity
from eventweaver.evaluation.event_tmr.eval_event_metrics import compute_fid

from eventweaver import paths as _paths


def check_frozen_inputs(split, pairs, galleries):
    """Slot pairs (without their text fields) and the full 64-event galleries must equal the paper's frozen
    evaluation inputs; a mismatch means the data root was not rebuilt from the paper annotations."""
    ref = json.loads((Path(__file__).resolve().parent / f'configs/frozen_inputs_{split}.json').read_text())
    got = {s: [{k: v for k, v in p.items() if k not in ('text_i', 'text_j')} for p in v] for s, v in pairs.items()}
    if got != ref['pairs'] or [list(map(int, g)) for g in galleries] != ref['galleries']:
        raise ValueError(f'{split}: pair or gallery inputs differ from the paper evaluation inputs')


SLOTS = ('direction', 'side', 'manner')


DIR_GROUPS = {'left/right': {'left', 'right'}, 'up/down': {'up', 'down'}, 'cw/ccw': {'clockwise', 'counterclockwise'}}


DEFAULT_RULERS = ['side_dirlr_s0=side_dirlr_seed0_best.ckpt', 'side_dirlr_s1=side_dirlr_seed1_best.ckpt']


FROZEN = _paths.asset_dir('evaluators') / 'event_tmr'   # side_dirlr_seed{0,1}_best.ckpt
SUMS = Path(__file__).resolve().parent / 'configs/SHA256SUMS'


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def resolve_rulers(specs):
    """NAME=path; relative paths are relative to frozen/. Files under frozen/ are first checked against SHA256SUMS."""
    sums = dict(reversed(l.split()) for l in open(SUMS))
    out = []
    for s in specs:
        name, p = s.split('=', 1); p = Path(p)
        p = p if p.is_absolute() else FROZEN / p
        rec = {'name': name, 'path': str(p), 'sha256': sha256(p)}
        if p.parent == FROZEN:
            assert sums.get(p.name) == rec['sha256'], f'{p.name}: sha256 does not match frozen/SHA256SUMS'
            rec['frozen_verified'] = True
        out.append(rec)
    return out


class NormBank:
    """BankSet (aligned to the GT row order; asserts the same sample_id set and equal per-item lengths) + normalisation with the TMR normaliser."""

    def __init__(self, bank, nz):
        self.bank, self.nz = bank, nz

    def feats(self):
        return [self.nz(torch.from_numpy(np.ascontiguousarray(self.bank[i][0], dtype=np.float32))) for i in range(len(self.bank))]


def direction_groups(pairs_dir):
    return np.array([next((g for g, s in DIR_GROUPS.items() if {p['vi'], p['vj']} <= s),
                          'fwd_bwd' if {p['vi'], p['vj']} == {'forward', 'backward'} else 'mixed') for p in pairs_dir])


def evaluate_one_ruler(ruler, gt, banks, nz, pairs, full, cmp_pairs, n_boot):
    model, info = HC.load_tmr(ruler['path'])
    te = HC.encode_texts(model, gt.text)
    emb = {'GT': HC.encode_motions(model, HC.gt_feats(gt, nz))}
    for name, b in banks.items():
        emb[name] = HC.encode_motions(model, b.feats())
    for name, me in emb.items():                                      # dot product = cosine requires this
        n2 = np.linalg.norm(me, axis=1)
        assert np.allclose(n2, 1.0, atol=1e-3), f'{name}: motion embeddings are not normalised'
    assert np.allclose(np.linalg.norm(te, axis=1), 1.0, atol=1e-3)
    motions = [r['sample_id'] for r in gt.rows]
    gdir = direction_groups(pairs['direction'])
    res, pe, pp = {}, {}, {}
    for name, me in emb.items():
        hit, dist = E.per_event(te, me, full)
        mat = np.concatenate([np.asarray(calculate_R_precision(te[np.asarray(g)], me[np.asarray(g)], top_k=3, sum_all=False),
                                         dtype=np.float64) for g in full])
        r = {'R01_g64': float(np.nanmean(hit)), 'R02_g64': float(mat[:, 1].mean()), 'R03_g64': float(mat[:, 2].mean()),
             'MMDist_l2norm': float(np.nanmean(dist)), 'n_used': int((~np.isnan(hit)).sum())}
        if name != 'GT':
            r['FID_vs_GT'] = float(compute_fid(me, emb['GT']))
        np.random.seed(20261009)
        r['Diversity'] = float(calculate_diversity(me, min(300, len(me) // 2)))
        r['slots'], pp[name] = {}, {}
        for s in SLOTS:
            sp = P.score_pairs(me, te, pairs[s], gt.rows, n_boot, 101, rng_seed=777)
            pp[name][s] = {k: np.asarray(v) for k, v in sp.pop('_per_pair').items()}
            r['slots'][s] = {k: sp[k] for k in ('n_pairs', 'acc_query', 'acc_bidirectional', 'CTRL_shuffle_acc_query', 'CTRL_crossverb_acc_query')}
        r['direction_by_group'] = {g: {'n_pairs': int((gdir == g).sum()), 'acc_bidirectional': float(pp[name]['direction']['bidir'][gdir == g].mean())}
                                   for g in ('left/right', 'up/down', 'fwd_bwd', 'cw/ccw') if (gdir == g).any()}
        res[name], pe[name] = r, (hit, dist)
    paired = {}
    for b, c in cmp_pairs:
        d = {'R01_g64': E.boot(pe[b][0] - pe[c][0], motions, n_boot, 11), 'MMDist_l2norm': E.boot(pe[b][1] - pe[c][1], motions, n_boot, 12)}
        for s in SLOTS:
            d[f'{s}_acc_bidirectional'] = P.boot_pairs(pp[b][s]['bidir'] - pp[c][s]['bidir'], n_boot, 212)
        for g in ('left/right', 'up/down', 'fwd_bwd'):
            m = gdir == g
            if m.any():
                d[f'direction[{g}]_acc_bidirectional'] = P.boot_pairs(pp[b]['direction']['bidir'][m] - pp[c]['direction']['bidir'][m], n_boot, 213)
        paired[f'{b}_minus_{c}'] = d
    return {'ruler': ruler, 'load_info': info, 'per_bank': res, 'paired': paired}, emb


def summarize(per_ruler, names, cmp_pairs):
    """Across rulers: mean [min, max] of each metric; paired differences: the mean of each ruler and the number of rulers whose 95% CI lies entirely above / below 0."""
    R = list(per_ruler.values())
    agg = lambda vals: {'mean': float(np.mean(vals)), 'min': float(np.min(vals)), 'max': float(np.max(vals))}
    lv = {}
    for n in ['GT'] + names:
        x = [r['per_bank'][n] for r in R]
        lv[n] = {k: agg([y[k] for y in x]) for k in ('R01_g64', 'R02_g64', 'R03_g64', 'MMDist_l2norm', 'Diversity') + (('FID_vs_GT',) if n != 'GT' else ())}
        for s in SLOTS:
            lv[n][f'{s}_acc_bidirectional'] = agg([y['slots'][s]['acc_bidirectional']['mean'] for y in x])
        for g in x[0]['direction_by_group']:
            lv[n][f'direction[{g}]_acc_bidirectional'] = agg([y['direction_by_group'][g]['acc_bidirectional'] for y in x])
    pd = {}
    for b, c in cmp_pairs:
        k = f'{b}_minus_{c}'
        pd[k] = {m: {'mean': agg([r['paired'][k][m]['mean'] for r in R]),
                     'n_rulers_ci_above_0': sum(r['paired'][k][m]['ci95'][0] > 0 for r in R),
                     'n_rulers_ci_below_0': sum(r['paired'][k][m]['ci95'][1] < 0 for r in R), 'n_rulers': len(R)}
                 for m in R[0]['paired'][k]}
    return {'level': lv, 'paired': pd}


def write_md(out_dir, summ, meta):
    f3 = lambda d: f"{d['mean']:.3f} [{d['min']:.3f}, {d['max']:.3f}]"
    L = ['# Evaluation of generated results (HumanML3D event-level TMR rulers)', '',
         f"split {meta['split']} | {meta['n_events']} events | rulers {', '.join(r['name'] for r in meta['rulers'])} | format: mean across rulers [min, max] | "
         f"retrieval gallery = 64 ({meta['n_full_batches']} full batches) | chance level of the bidirectional accuracies 0.25", '',
         '| bank | R01_g64 | R03_g64 | MMDist | FID_vs_GT | Diversity | direction | direction left/right | side | manner |', '|---|---|---|---|---|---|---|---|---|---|']
    for n, v in summ['level'].items():
        L.append(f"| {n} | {f3(v['R01_g64'])} | {f3(v['R03_g64'])} | {f3(v['MMDist_l2norm'])} | {f3(v['FID_vs_GT']) if 'FID_vs_GT' in v else '—'} | "
                 f"{f3(v['Diversity'])} | {f3(v['direction_acc_bidirectional'])} | {f3(v['direction[left/right]_acc_bidirectional']) if 'direction[left/right]_acc_bidirectional' in v else '—'} | "
                 f"{f3(v['side_acc_bidirectional'])} | {f3(v['manner_acc_bidirectional'])} |")
    L += ['', '## Paired differences (paired bootstrap per ruler; "CI>0 / CI<0" = number of rulers whose 95% CI lies entirely above / below 0)', '',
          '| comparison | metric | mean across rulers [min, max] | CI>0 | CI<0 |', '|---|---|---|---|---|']
    for k, d in summ['paired'].items():
        for m, v in d.items():
            L.append(f"| {k} | {m} | {v['mean']['mean']:+.3f} [{v['mean']['min']:+.3f}, {v['mean']['max']:+.3f}] | "
                     f"{v['n_rulers_ci_above_0']}/{v['n_rulers']} | {v['n_rulers_ci_below_0']}/{v['n_rulers']} |")
    (out_dir / 'summary.md').write_text('\n'.join(L) + '\n')
    return L


def make_self_test_banks(gt, tmp: Path):
    """The two self-test banks (written as npz, read through exactly the path of real banks):
    GTcopy = GT unchanged; GTshuf = shuffled only among events of equal length (the length assertion still holds, but motion and text are mismatched)."""
    feats = HC.gt_feats(gt, lambda x: x)                               # identity "normalisation" => raw 141-D
    ids = np.array([r['clip_id'] for r in gt.rows]); lens = np.array([len(f) for f in feats], np.int32)
    X = np.zeros((len(feats), int(lens.max()), 141), np.float32)
    for i, f in enumerate(feats):
        X[i, :len(f)] = f.numpy()
    rng = np.random.default_rng(0); perm = np.arange(len(ids))
    for L_ in np.unique(lens):
        idx = np.where(lens == L_)[0]; perm[idx] = rng.permutation(idx)
    tmp.mkdir(parents=True, exist_ok=True)
    np.savez(tmp / 'GTcopy.npz', sample_ids=ids, feat141=X, lengths=lens)
    np.savez(tmp / 'GTshuf.npz', sample_ids=ids, feat141=X[perm], lengths=lens)
    return {'GTcopy': tmp / 'GTcopy.npz', 'GTshuf': tmp / 'GTshuf.npz'}, float((perm != np.arange(len(ids))).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='append', default=[], metavar='NAME=NPZ')
    ap.add_argument('--pair', action='append', default=[], metavar='B-A', help='paired difference B-A between arms; default = neighbouring arms + first and last (every arm - GT is always computed)')
    ap.add_argument('--ruler', action='append', default=None, metavar='NAME=CKPT', help='default = the two side_dirlr seeds of frozen/')
    ap.add_argument('--split', default='test', choices=['val', 'test'])
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args()
    if bool(a.arm) == a.self_test:
        print('give either --arm (evaluate generated results) or --self-test (tool self-test), not both', file=sys.stderr); return 2
    t0 = time.time()
    rulers = resolve_rulers(a.ruler or DEFAULT_RULERS)
    gt = ClipSet(a.split, HC.CLIPS)
    for r in gt.rows:
        r['slots'] = legacy_slots(r['slots'])
    nz = HC.normalizer()
    shuf_frac = None
    if a.self_test:
        arm_paths, shuf_frac = make_self_test_banks(gt, a.out_dir / '_selftest_banks')
    else:
        arm_paths = {}
        for s in a.arm:
            if '=' not in s:
                print(f'--arm must be NAME=NPZ: {s!r}', file=sys.stderr); return 2
            k, v = s.split('=', 1)
            if k == 'GT' or k in arm_paths or not Path(v).is_file():
                print(f'--arm {s!r}: the name must not be GT or repeated, and the file must exist', file=sys.stderr); return 2
            arm_paths[k] = Path(v)
    names = list(arm_paths)
    cmp_pairs = [tuple(x.split('-', 1)) for x in a.pair] if a.pair else (
        [(names[i + 1], names[i]) for i in range(len(names) - 1)] + ([(names[-1], names[0])] if len(names) > 2 else []))
    for b, c in cmp_pairs:
        if b not in arm_paths or c not in arm_paths:
            print(f'--pair {b}-{c} has an undefined arm', file=sys.stderr); return 2
    cmp_pairs = [(n, 'GT') for n in names] + cmp_pairs
    banks = {k: NormBank(E.BankSet(gt, v), nz) for k, v in arm_paths.items()}   # BankSet asserts the same set + per-item lengths
    pairs = {s: P.pair_up(gt.rows, P.eligible(gt.rows, s), s) for s in SLOTS}
    full = [g for g in batches(gt, 64, 3407) if len(g) == 64]
    check_frozen_inputs(a.split, pairs, full)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    per_ruler = {}
    for ru in rulers:
        res, emb = evaluate_one_ruler(ru, gt, banks, nz, pairs, full, cmp_pairs, a.n_boot)
        per_ruler[ru['name']] = res
        (a.out_dir / f"eval_ruler_{ru['name']}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
        print(ru['name'], {n: round(v['R01_g64'], 4) for n, v in res['per_bank'].items()}, flush=True)
    summ = summarize(per_ruler, names, cmp_pairs)
    meta = {'tool': 'eventweaver.evaluation.event_tmr.eval_generated', 'argv': sys.argv, 'host': socket.gethostname(),
            'split': a.split, 'clips': str(HC.CLIPS), 'n_events': len(gt.rows), 'n_full_batches': len(full),
            'n_pairs': {s: len(v) for s, v in pairs.items()}, 'rulers': rulers,
            'banks': {k: {'path': str(v), 'bytes': v.stat().st_size} for k, v in arm_paths.items()},
            'normalizer': '$EVENTWEAVER_CHECKPOINTS/evaluators/tmr_normalizer (hev_common.normalizer)', 'seconds': round(time.time() - t0, 1),
            'self_test': a.self_test}
    (a.out_dir / 'summary.json').write_text(json.dumps({'meta': meta, **summ}, ensure_ascii=False, indent=1, default=float))
    (a.out_dir / 'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print('\n'.join(write_md(a.out_dir, summ, meta)))
    if not a.self_test:
        return 0
    # ---- self-test checks (always 4) ----
    R0 = next(iter(per_ruler.values()))
    g, c, s = R0['per_bank']['GT'], R0['per_bank']['GTcopy'], R0['per_bank']['GTshuf']
    keys = ['R01_g64', 'R03_g64', 'MMDist_l2norm', 'Diversity']
    J = {'S1 GTcopy equals GT value by value (retrieval / MMDist / Diversity / three slots bidirectional)':
             max(abs(g[k] - c[k]) for k in keys) == 0.0 and all(g['slots'][x]['acc_bidirectional']['mean'] == c['slots'][x]['acc_bidirectional']['mean'] for x in SLOTS),
         'S2 FID of GTcopy ~ 0 (< 1e-4; sqrtm numerical error)': abs(c['FID_vs_GT']) < 1e-4,
         'S3 retrieval of GTshuf collapses to near chance (R01_g64 < 3/64) while FID stays ~ 0 (same set of motions)': s['R01_g64'] < 3 / 64 and abs(s['FID_vs_GT']) < 1e-4,
         'S4 paired differences GTcopy - GT all 0, R01 paired-difference CI of GTshuf - GT entirely < 0':
             all(v['mean'] == 0.0 for v in R0['paired']['GTcopy_minus_GT'].values()) and R0['paired']['GTshuf_minus_GT']['R01_g64']['ci95'][1] < 0}
    assert len(J) == 4
    detail = {'GT': {k: g[k] for k in keys}, 'GTcopy': {k: c[k] for k in keys + ['FID_vs_GT']}, 'GTshuf': {k: s[k] for k in keys + ['FID_vs_GT']},
              'shuffled_fraction': shuf_frac}
    (a.out_dir / 'self_test.json').write_text(json.dumps({'judgments': J, 'detail': detail}, ensure_ascii=False, indent=1, default=float))
    for k, v in J.items():
        print('PASS' if v else 'FAIL', k)
    print(json.dumps(detail, ensure_ascii=False, default=float))
    for p in (a.out_dir / '_selftest_banks').glob('*.npz'):
        p.unlink()
    (a.out_dir / '_selftest_banks').rmdir()
    return 0 if all(J.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
