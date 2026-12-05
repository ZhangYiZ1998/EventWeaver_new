#!/usr/bin/env python3
"""Per-sample paired comparison of whole-sequence evaluations: reads the emb.npz written by eventweaver.evaluation.sequence_tmr (same evaluator, same samples) and gives the 95% CI of A - B by source-group cluster bootstrap.

Two quantities per sample (embeddings L2-normalised first):
  ts = cos(text embedding, generated-motion embedding)     -- text alignment (per-sample MMDist)
  gs = cos(GT motion embedding, generated-motion embedding) -- closeness to the real motion
usage: python -m eventweaver.evaluation.paired_sequence --a <dirA> --b <dirB> --split base_test [--name A-B]; dirA / dirB each hold emb.npz (with gen_motion).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

from eventweaver.evaluation.tmr_support import shard_rows


def l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def load(d):
    z = np.load(Path(d) / 'emb.npz')
    ids = [str(s) for s in z['sample_ids']]
    T, Mg, Mb = l2(z['text']), l2(z['gt_motion']), l2(z['gen_motion'])
    return ids, (T * Mb).sum(1), (Mg * Mb).sum(1), (T * Mg).sum(1)


def boot(diff, grp, n=2000, seed=0):
    g = np.unique(grp, return_inverse=True)[1]; G = g.max() + 1
    s = np.bincount(g, weights=diff, minlength=G); c = np.bincount(g, minlength=G)
    rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        out[i] = (w * s).sum() / (w * c).sum()
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True); ap.add_argument('--b', required=True)
    ap.add_argument('--split', required=True, nargs='+'); ap.add_argument('--name', default='A-B')
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args()
    grp_of = {k: r['group'] for k, r in shard_rows(a.split).items()}
    ia, tsa, gsa, tg = load(a.a); ib, tsb, gsb, tgb = load(a.b)
    if ia != ib:
        raise SystemExit('the two emb files hold the samples in different orders')
    assert np.allclose(tg, tgb), 'the two runs have different GT / text embeddings (not the same evaluator?)'
    za, zb = np.load(Path(a.a) / 'emb.npz'), np.load(Path(a.b) / 'emb.npz')
    for k in ('text', 'gt_motion', 'sent'):   # same ruler: a common rotation would preserve the cosines above
        if za[k].shape != zb[k].shape or not np.allclose(za[k], zb[k], rtol=1e-6, atol=1e-6):
            raise SystemExit(f'the two runs have different reference vectors ({k}): not the same evaluator / data')
    grp = np.array([grp_of[k] for k in ia])
    res = dict(name=a.name, a=a.a, b=a.b, n=len(ia), n_groups=int(len(set(grp))),
               gt_text_cos=round(float(tg.mean()), 4))
    for nm, x, y in (('text_cos', tsa, tsb), ('gt_cos', gsa, gsb)):
        d = x - y
        res[nm] = dict(a=round(float(x.mean()), 4), b=round(float(y.mean()), 4), diff=round(float(d.mean()), 4),
                       ci95=boot(d, grp), frac_a_better=round(float((d > 0).mean()), 3))
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
