#!/usr/bin/env python3
"""Qualification of trained rulers on the ground-truth test library. Retrieval as in the HumanML3D event-level TMR
evaluation: embedding = mean + L2 normalisation (cosine), gallery 64 full batches (train_event_eval141.batches(ds, 64,
3407)), per-clip R@1 / R@3 and MMDist (eval_a1_arms.per_event), seed differences by sample bootstrap (eval_a1_arms.boot).
The only difference: the unique key within a batch = sample id (a FrankenMotion clip has no verb, and clips of one sample
often share a window and would be false negatives of each other) + text.
Checks (2 per checkpoint, fixed): Q1 R@1_g64 > 4 x chance (4/64); Q2 control: texts and motions randomly mismatched ->
R@1_g64 < 2 x chance (the reading comes from the pairing, not from the batch structure).
usage: python -m experiments.frankenmotion_substitution.rulers.qualify --ruler frankenmotion --ckpt s0=DIR/best.ckpt
       [--ckpt s1=...] --out X.json [--text-cache DIR] [--normalizer DIR] [--lib DIR]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from eventweaver.evaluation.event_tmr import eval_a1_arms as E
from eventweaver.evaluation.event_tmr import hev_common as HC
from eventweaver.evaluation.event_tmr.metrics import calculate_R_precision
from eventweaver.evaluation.event_tmr.train_event_eval141 import batches
from eventweaver.evaluation.tmr.motion import Normalizer
from eventweaver.evaluation.tmr_support import CachedTextSource
from experiments.frankenmotion_substitution.rulers import common as C

CHANCE = 1 / 64


class GT:
    """train_event_eval141.batches needs .ident and .eval_rows() (event_text_or_fallback reads event_text)."""

    def __init__(self, lib, normalizer=None, split='test'):
        self.rows = [json.loads(l) for l in open(lib / split / 'clips.jsonl')]
        off = np.load(lib / split / 'offsets.npy')
        F = np.load(lib / split / 'feat141.npy', mmap_mode='r')
        self.raw = [np.asarray(F[s:e], np.float32) for s, e in off]
        self.text = [r['local_text'] for r in self.rows]
        self.ident = [r['sample_id'] for r in self.rows]
        assert all(len(f) == r['n_frames'] == r['clip'][1] - r['clip'][0] + 1 for f, r in zip(self.raw, self.rows))
        if normalizer is not None:
            nz = Normalizer(base_dir=str(normalizer), eps=1e-12)
            self.feats = [nz(torch.from_numpy(f)) for f in self.raw]

    def __len__(self):
        return len(self.rows)

    def eval_rows(self):
        return [{'verb': '', 'name': r['sample_id'], 'event_text': t} for r, t in zip(self.rows, self.text)]


def common_args(ap):
    ap.add_argument('--text-cache', type=Path, default=C.root() / 'text_cache')
    ap.add_argument('--normalizer', type=Path, default=C.root() / 'normalizer')
    ap.add_argument('--lib', type=Path, default=None, help='default: the library of the ruler')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ruler', choices=sorted(C.RULERS), required=True)
    ap.add_argument('--ckpt', action='append', required=True, help='NAME=path of a ruler checkpoint')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--out', type=Path, required=True)
    common_args(ap)
    a = ap.parse_args()
    lib = a.lib or C.lib_dir(C.RULERS[a.ruler])
    HC._TXT = CachedTextSource(a.text_cache)                                # text source of hev_common.encode_texts
    gt = GT(lib, a.normalizer)
    full = [g for g in batches(gt, 64, 3407) if len(g) == 64]
    assert full, 'no full batch'
    perm = np.random.default_rng(5).permutation(len(gt))
    res, hits, checks = {}, {}, {}
    for spec in a.ckpt:
        name, path = spec.split('=', 1)
        m, info = HC.load_tmr(path)
        te = HC.encode_texts(m, gt.text)
        me = HC.encode_motions(m, gt.feats)
        h, d = E.per_event(te, me, full)
        hc, _ = E.per_event(te, me[perm], full)                            # control: motions randomly mismatched
        mat = [np.asarray(calculate_R_precision(te[np.asarray(g)], me[np.asarray(g)], top_k=3, sum_all=False), dtype=np.float64) for g in full]
        r3 = float(np.concatenate(mat)[:, 2].mean())
        hits[name] = h
        res[name] = {'R01_g64': float(np.nanmean(h)), 'R03_g64': r3, 'MMDist_l2norm': float(np.nanmean(d)),
                     'R01_g64_shuffled': float(np.nanmean(hc)), 'n_used': int((~np.isnan(h)).sum()), 'n_test': len(gt),
                     'n_full_batches': len(full), 'ckpt': path, **info}
        checks[f'{name} Q1 R@1_g64 > 4 x chance'] = res[name]['R01_g64'] > 4 * CHANCE
        checks[f'{name} Q2 mismatched control R@1_g64 < 2 x chance'] = res[name]['R01_g64_shuffled'] < 2 * CHANCE
        print(name, json.dumps(res[name], ensure_ascii=False, default=str), flush=True)
    names = [s.split('=', 1)[0] for s in a.ckpt]
    seed_diff = {f'{n}_minus_{names[0]}': {'R01_g64': E.boot(hits[n] - hits[names[0]], gt.ident, a.n_boot, 11)} for n in names[1:]}
    for k, v in checks.items():
        print(('PASS ' if v else 'FAIL ') + k, flush=True)
    rep = {'ruler': a.ruler, 'lib': str(lib), 'split': 'test', 'gallery': 64, 'chance': CHANCE, 'per_ckpt': res,
           'seed_diff': seed_diff, 'checks': checks, 'n_pass': sum(checks.values()), 'n_total': len(checks)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    return 0 if rep['n_pass'] == rep['n_total'] == 2 * len(a.ckpt) else 1


if __name__ == '__main__':
    sys.exit(main())
