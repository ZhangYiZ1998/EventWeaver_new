#!/usr/bin/env python3
"""Scoring of generated banks with one ruler (each model is sampled with the requests of its own label arm; every bank
passes all three rulers; comparisons only within one ruler).

One run = one ruler (--ruler frankenmotion | eventweaver | sequence) x several generation banks (--bank ARM_sK=generate.py
output). Clips: every row of the ruler's test library (sample + closed clip [s, e]). The whole generated 141-D motion is
cut to [s, e + 1) with eventweaver/evaluation/crop141.py (first-frame delta heading = I, planar velocity = 0, floor change
by FK, other channels sliced), consistent with the library's crop-then-convert; the sequence ruler's clip is [0, T - 1],
also through crop141 (delta floor = 0).
Metrics are the HumanML3D event-level functions: R01 / R02 / R03_g64 (full batches of batches(gt, 64, 3407) in ground-truth
row order, unique key = sample id + text, as qualify.py), MMDist (L2-normalised embeddings), FID_vs_GT (compute_fid on
unit vectors), Diversity (np.random.seed(20261009)). Several seeds: metrics per seed; the arm reading = mean over seeds
[min, max] (embeddings are not averaged). Paired differences (--pair A-B, default all pairs): per-clip hits / distances
averaged over seeds, then sample-clustered bootstrap (eval_a1_arms.boot).

Self-checks (every run, always 3; any failure -> exit 1 without scores):
  T1 crop141: ground-truth whole motion (data141 test, the same 141-D the generator was given) cut with crop141 vs the
     library feat141: [0:140] max diff <= 1e-4; height [140] median not above, P95 at most half of direct slicing (control).
  T2 ground truth through crop141 scored: |R01_g64 - R01_g64 of the library| <= 0.01.
  T3 control: ground-truth clips randomly mismatched (default_rng(5), as qualify.py) -> R01_g64 < 2/64.
usage: python -m experiments.frankenmotion_substitution.rulers.evaluate --ruler frankenmotion --ckpt s1=DIR/best.ckpt
       --bank F_s0=GEN/F_s0 --bank E_s0=GEN/E_s0 ... --out X.json [--data141 DIR] [--text-cache DIR] [--normalizer DIR]"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from eventweaver.evaluation import crop141 as CR
from eventweaver.evaluation.event_tmr import eval_a1_arms as E
from eventweaver.evaluation.event_tmr import hev_common as HC
from eventweaver.evaluation.event_tmr.eval_event_metrics import compute_fid
from eventweaver.evaluation.event_tmr.metrics import calculate_R_precision, calculate_diversity
from eventweaver.evaluation.event_tmr.train_event_eval141 import batches
from eventweaver.evaluation.tmr.motion import Normalizer
from eventweaver.evaluation.tmr_support import CachedTextSource
from experiments.frankenmotion_substitution import paths
from experiments.frankenmotion_substitution.rulers import common as C
from experiments.frankenmotion_substitution.rulers.qualify import GT, common_args

CHANCE = 1 / 64


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_full_gt(d141: Path):
    """Ground-truth whole 141-D of the test split (the motion the generator was given), keyid -> [T, 141]."""
    base = d141 / 'test'
    idx = [json.loads(l) for l in open(base / 'index.jsonl')]
    off = np.load(base / 'offsets.npy')
    F = np.load(base / 'feat141.npy', mmap_mode='r')
    assert len(off) == len(idx) + 1 and all(int(off[i]) == m['offset'] and int(off[i + 1] - off[i]) == m['frames'] for i, m in enumerate(idx))
    return {m['keyid']: np.asarray(F[m['offset']:m['offset'] + m['frames']], np.float32) for m in idx}


def load_bank(path: Path):
    done = json.loads((path / 'DONE.json').read_text())
    assert sha256(path / 'gen141.npy') == done['gen141_sha256'], f'{path}: gen141 sha differs from DONE.json'
    g = np.load(path / 'gen141.npy')
    off = np.load(path / 'offsets.npy')
    rows = [json.loads(l) for l in open(path / 'rows.jsonl')]
    meta = json.loads((path / 'run_meta.json').read_text())
    assert len(rows) == len(off) == done['n']
    return {r['keyid']: g[s:e] for r, (s, e) in zip(rows, off)}, meta


def crop_bank(full: dict, gt: GT):
    """Whole-motion bank (keyid -> [T, 141]) -> clips in gt.rows order (not normalised). Length must equal T_sample."""
    out, ry = [], {}
    for r in gt.rows:
        x = full[r['sample_id']]
        assert len(x) == r['T_sample'], (r['sample_id'], len(x), r['T_sample'])
        if r['sample_id'] not in ry:
            ry[r['sample_id']] = CR.rel_joint_height(x)
        s, e = r['clip']
        out.append(CR.crop141(x, s, e + 1, ry[r['sample_id']]))
    return out


def scores(model, te, feats, nz, full_batches, gt_emb=None):
    me = HC.encode_motions(model, [nz(torch.from_numpy(f)) for f in feats])
    assert np.allclose(np.linalg.norm(me, axis=1), 1.0, atol=1e-3)
    hit, dist = E.per_event(te, me, full_batches)
    mat = np.concatenate([np.asarray(calculate_R_precision(te[np.asarray(g)], me[np.asarray(g)], top_k=3, sum_all=False),
                                     dtype=np.float64) for g in full_batches])
    r = {'R01_g64': float(np.nanmean(hit)), 'R02_g64': float(mat[:, 1].mean()), 'R03_g64': float(mat[:, 2].mean()),
         'MMDist_l2norm': float(np.nanmean(dist)), 'n_used': int((~np.isnan(hit)).sum())}
    if gt_emb is not None:
        r['FID_vs_GT'] = float(compute_fid(me, gt_emb))
    np.random.seed(20261009)
    r['Diversity'] = float(calculate_diversity(me, min(300, len(me) // 2)))
    return r, hit, dist, me


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ruler', choices=sorted(C.RULERS), required=True)
    ap.add_argument('--ckpt', required=True, help='NAME=path of the selected ruler checkpoint')
    ap.add_argument('--bank', action='append', default=[], help='ARM_sK=generate.py output; ARM = the part before the underscore')
    ap.add_argument('--pair', action='append', default=[], help='A-B (arm names); default: all pairs')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--data141', type=Path, default=paths.work_dir() / 'data141')
    ap.add_argument('--out', type=Path, required=True)
    common_args(ap)
    a = ap.parse_args()
    t0 = time.time()
    lib = a.lib or C.lib_dir(C.RULERS[a.ruler])
    HC._TXT = CachedTextSource(a.text_cache)
    gt = GT(lib)
    nz = Normalizer(base_dir=str(a.normalizer), eps=1e-12)
    full_batches = [g for g in batches(gt, 64, 3407) if len(g) == 64]
    assert full_batches
    rname, rpath = a.ckpt.split('=', 1)
    model, info = HC.load_tmr(rpath)
    te = HC.encode_texts(model, gt.text)
    assert np.allclose(np.linalg.norm(te, axis=1), 1.0, atol=1e-3)
    samples = [r['sample_id'] for r in gt.rows]

    checks, selft = {}, {}
    fullgt = load_full_gt(a.data141)
    gtc = crop_bank(fullgt, gt)
    body = np.array([np.abs(c[:, :140] - g[:, :140]).max() for c, g in zip(gtc, gt.raw)])
    h_ours = np.array([np.abs(c[:, 140] - g[:, 140]).max() for c, g in zip(gtc, gt.raw)])
    h_naive = np.array([np.abs(fullgt[r['sample_id']][r['clip'][0]:r['clip'][1] + 1, 140] - g[:, 140]).max()
                        for r, g in zip(gt.rows, gt.raw)])
    q = lambda v: {'median': float(np.median(v)), 'p95': float(np.percentile(v, 95)), 'max': float(v.max())}  # noqa: E731
    selft['T1'] = {'ch0_140_max_abs': q(body), 'height_ours': q(h_ours), 'height_naive_control': q(h_naive)}
    if a.ruler == 'sequence':                                              # whole sequence: slicing = the whole, height control is 0
        checks['T1 crop141 (whole sequence: [0:141] max diff <= 1e-4)'] = bool(body.max() <= 1e-4 and h_ours.max() <= 1e-4)
    else:
        checks['T1 crop141 ([0:140] <= 1e-4; height median <= direct slicing, P95 <= half of it)'] = bool(
            body.max() <= 1e-4 and np.median(h_ours) <= np.median(h_naive) and np.percentile(h_ours, 95) <= 0.5 * np.percentile(h_naive, 95))
    r_lib, hit_gt, dist_gt, gt_emb = scores(model, te, gt.raw, nz, full_batches)
    r_crop, _, _, _ = scores(model, te, gtc, nz, full_batches, gt_emb)
    selft['T2'] = {'R01_lib': r_lib['R01_g64'], 'R01_gt_crop141': r_crop['R01_g64'], 'FID_gt_crop_vs_lib': r_crop['FID_vs_GT']}
    checks['T2 ground truth through crop141 vs library |dR01| <= 0.01'] = abs(r_lib['R01_g64'] - r_crop['R01_g64']) <= 0.01
    perm = np.random.default_rng(5).permutation(len(gt))
    r_shuf, _, _, _ = scores(model, te, [gtc[p] for p in perm], nz, full_batches)
    selft['T3'] = {'R01_shuffled': r_shuf['R01_g64']}
    checks['T3 control: randomly mismatched clips R01 < 2/64'] = r_shuf['R01_g64'] < 2 * CHANCE
    for k, v in checks.items():
        print(('PASS ' if v else 'FAIL ') + k, flush=True)
    print('selftest', json.dumps(selft, ensure_ascii=False), flush=True)
    rep = {'ruler': a.ruler, 'lib': str(lib), 'ckpt': {'name': rname, 'path': rpath, 'sha256': sha256(rpath), **info},
           'gallery': 64, 'n_clips': len(gt), 'n_full_batches': len(full_batches), 'selftest': selft, 'checks': checks,
           'GT': r_lib, 'per_bank': {}, 'per_arm': {}, 'paired': {}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if not all(checks.values()):
        a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
        return 1

    hits, dists, arms = {}, {}, {}
    for spec in a.bank:
        name, path = spec.split('=', 1)
        arm = name.split('_')[0]
        full, meta = load_bank(Path(path))
        r, h, d, _ = scores(model, te, crop_bank(full, gt), nz, full_batches, gt_emb)
        r.update({'seed': meta['seed'], 'gen_dir': path, 'ckpt_sha256': meta['ckpt_sha256'], 'cuda_device': meta.get('cuda_device')})
        rep['per_bank'][name] = r
        arms.setdefault(arm, []).append(name)
        hits[name], dists[name] = h, d
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
    keys = ('R01_g64', 'R02_g64', 'R03_g64', 'MMDist_l2norm', 'FID_vs_GT', 'Diversity')
    ah, ad = {}, {}
    for arm, names in arms.items():
        rep['per_arm'][arm] = {'seeds': [rep['per_bank'][n]['seed'] for n in names],
                               **{k: {'mean': float(np.mean([rep['per_bank'][n][k] for n in names])),
                                      'min': float(np.min([rep['per_bank'][n][k] for n in names])),
                                      'max': float(np.max([rep['per_bank'][n][k] for n in names]))} for k in keys}}
        ah[arm] = np.nanmean(np.stack([hits[n] for n in names]), 0)
        ad[arm] = np.nanmean(np.stack([dists[n] for n in names]), 0)
    ah['GT'], ad['GT'] = hit_gt, dist_gt
    pairs = [tuple(p.split('-', 1)) for p in a.pair] or [(x, y) for i, x in enumerate(sorted(arms)) for y in sorted(arms)[i + 1:]]
    pairs += [(x, 'GT') for x in sorted(arms)]
    for x, y in pairs:
        rep['paired'][f'{x}_minus_{y}'] = {'R01_g64': E.boot(ah[x] - ah[y], samples, a.n_boot, 11),
                                          'MMDist_l2norm': E.boot(ad[x] - ad[y], samples, a.n_boot, 12)}
    rep['elapsed_s'] = round(time.time() - t0, 1)
    a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(f'[evaluate] ruler={a.ruler} done {rep["elapsed_s"]}s -> {a.out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
