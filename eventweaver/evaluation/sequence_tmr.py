#!/usr/bin/env python3
"""Whole-sequence evaluation with the frozen sequence-level TMR evaluator (default `$EVENTWEAVER_CHECKPOINTS/evaluators/sequence_tmr.ckpt`, trained on HumanML3D long sequences by sequence_tmr_train.py; another checkpoint via `--evaluator-ckpt`).

The same script scores the GT (without --bank) and generated banks (--bank), with the same preprocessing and the same split.
Building blocks (imported, not rewritten):
  eventweaver/evaluation/tmr_support.py  load_model / embed (sample_mean=True, deterministic), OnTheFlyTextSource, FID / diversity helpers, derive_seed
  eventweaver/evaluation/tmr/motion.py   Normalizer (the evaluator's own normaliser)
  eventweaver/evaluation/tmr_support.py  frechet_distance / activation_stats / fid_split_half / diversity / euclidean_pairs / l2norm
  eventweaver/evaluation/tmr/metrics.py  contrastive retrieval metrics
Convention: R@k = in-batch retrieval with gallery 64 (pool shuffled and taken item by item, no repeated text in a batch; additionally no repeated motion segment -- a HumanML3D motion has about 3 captions),
  mean +- std over 10 partitions, metric names carry g64; two MMDist variants (l2-normalised as the main one / raw); the FID reference = GT embeddings of the same samples; GT FID floor = two halves split by source group.
141-D: feat141 of the long-sequence shards (eventweaver/motion/repr141.py; floor = lowest joint of the clip, which only affects [140];
  that channel is additionally compared with the normaliser statistics). Texts are encoded on the fly, **without truncation** (captions longer than 33 / 64 tokens are reported).
Outputs: <out-dir>/result.json, <out-dir>/emb.npz (embeddings, reusable).
"""
from __future__ import annotations

import argparse, hashlib, json, sys, time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from eventweaver import paths as _paths
from eventweaver.evaluation.tmr.motion import Normalizer
from eventweaver.evaluation.tmr_support import (load_model, embed, OnTheFlyTextSource, frechet_distance,
                                                activation_stats, fid_split_half, diversity, euclidean_pairs, l2norm,
                                                EVAL_MAX_FRAMES, derive_seed, shard_rows)

CKPT = _paths.asset_dir('evaluators') / 'sequence_tmr.ckpt'
SHARDS = _paths.data_root() / 'datasets/long_sequence/shards'
G, N_REPS, DIV_TIMES = 64, 10, 300                       # DIV_TIMES as in the event-level generated-result evaluation
ROMO_TOKEN_MAX = 33                                      # reference caption length (tokens) of the evaluator recipe; only reported


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class BLongDS:
    """Long-sequence samples -> the evaluator's item structure. feats: {key: (T,141) float32}"""

    def __init__(self, ids, feats, caption, nz, text_source):
        self.ids, self.feats, self.caption, self.nz, self.text_source = list(ids), feats, caption, nz, text_source

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        s = self.ids[i]; f = self.feats[s]
        assert f.ndim == 2 and f.shape[1] == 141 and 0 < f.shape[0] <= EVAL_MAX_FRAMES, (s, f.shape)
        t, se = self.text_source(self.caption[s])
        return {'sample_id': s, 'motion': self.nz(torch.from_numpy(np.ascontiguousarray(f, dtype=np.float32))),
                'text': t, 'sent': se, 'start': 0, 'length': int(f.shape[0])}


def partition(ids, keys_of, seed):
    """The gallery-64 partition algorithm, with "no repeated text" generalised to "no repeated value for any of a group of keys"."""
    order = np.random.default_rng(seed).permutation(len(ids))
    pool = deque(ids[i] for i in order); batches = []
    while True:
        batch, seen, back = [], set(), []
        while len(batch) < G and pool:
            s = pool.popleft(); ks = keys_of[s]
            if seen & ks:
                back.append(s)
            else:
                seen |= ks; batch.append(s)
        if len(batch) < G:
            return batches
        batches.append(batch); pool.extendleft(reversed(back))


def retrieval(T, M, ids, keys_of, tag):
    from eventweaver.evaluation.tmr.metrics import all_contrastive_metrics
    row = {s: i for i, s in enumerate(ids)}; Tn, Mn = l2norm(T), l2norm(M); reps = []
    for rep in range(N_REPS):
        bs = partition(sorted(ids), keys_of, derive_seed('b_long_eval_romo', tag, rep)); acc = {}   # sorted first: the partition depends only on the sample set and the seed, not on input order
        for b in bs:
            r = np.array([row[s] for s in b])
            for k, v in all_contrastive_metrics(Tn[r] @ Mn[r].T, rounding=None).items():
                if not k.endswith('/len'):
                    acc[k] = acc.get(k, 0.0) + float(v)
        reps.append({f"{k.replace('/', '_')}_g{G}": (v / len(bs) / 100 if k.split('/')[-1].startswith('R') else v / len(bs)) for k, v in acc.items()})
        reps[-1]['_n_batches'] = len(bs)
    out = {k: {'mean': round(float(np.mean([r[k] for r in reps])), 4), 'std': round(float(np.std([r[k] for r in reps])), 4)}
           for k in reps[0] if not k.startswith('_')}
    out['_n_batches'] = reps[0]['_n_batches']; out['_n_reps'] = N_REPS
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, nargs='+', help='long-sequence split(s), merged if several (e.g. base_test adapt_test)')
    ap.add_argument('--bank', type=Path, default=None, help='generated bank; omit = evaluate the GT only')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=0, help='smoke run: first N items only')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--evaluator-ckpt', type=Path, default=CKPT, help='default = $EVENTWEAVER_CHECKPOINTS/evaluators/sequence_tmr.ckpt')
    a = ap.parse_args()
    t0 = time.time(); a.out_dir.mkdir(parents=True, exist_ok=True)

    rows = shard_rows(a.split)
    gt = {}
    for sp in a.split:
        off = np.load(SHARDS / sp / 'offsets.npy'); F = np.load(SHARDS / sp / 'feat141.npy', mmap_mode='r')
        ks = [k for k, r in rows.items() if r['_split'] == sp]
        assert len(ks) == len(off), (sp, len(ks), len(off))
        for k, (s, e) in zip(ks, off):
            gt[k] = np.asarray(F[s:e], dtype=np.float32)
            assert gt[k].shape[0] == rows[k]['length'], k
    if a.bank:
        z = np.load(a.bank); ids = [str(s) for s in z['sample_ids']]
        miss = [s for s in ids if s not in rows]
        if miss:
            raise SystemExit(f'{len(miss)} bank items are not in {a.split} (first ones {miss[:3]})')
        # every z['feat141'] decompresses the whole npz array; a slice is a view that keeps all of it in memory => read once, copy item by item
        BF, BL = z['feat141'], z['lengths']
        gen = {s: np.array(BF[j, :int(BL[j])], dtype=np.float32, copy=True) for j, s in enumerate(ids)}
        assert all(v.base is None for v in gen.values())
        del BF
        for s in ids:
            assert gen[s].shape[0] == rows[s]['length'], (s, gen[s].shape, rows[s]['length'])
    else:
        ids = list(rows)
    if a.limit:
        ids = ids[:a.limit]
    caption = {k: rows[k]['caption'] for k in ids}
    seg = {k: f"{rows[k]['motion']}|{rows[k]['start']}|{rows[k]['end']}" for k in ids}
    keys_of = {k: {('c', caption[k]), ('s', seg[k])} for k in ids}

    nz = Normalizer(base_dir=str(_paths.asset_dir('evaluators') / 'tmr_normalizer'), eps=1e-12)
    ts = OnTheFlyTextSource(max_len=512)
    ntok = np.array([len(ts.tok.tokenizer(caption[k])['input_ids']) for k in ids])
    assert ntok.max() < 512, f'caption exceeds the DistilBERT position limit: {ntok.max()}'
    model, load_info = load_model(a.evaluator_ckpt)
    assert load_info == {'missing': 0, 'unexpected': 0}, load_info
    Mg, T, S = embed(model, BLongDS(ids, gt, caption, nz, ts), ids, batch_size=a.batch_size, tag='gt')
    res = dict(evaluator=str(a.evaluator_ckpt), evaluator_sha256=sha(a.evaluator_ckpt), split=a.split, n=len(ids), bank=str(a.bank) if a.bank else None,
               n_segments=len(set(seg.values())), n_unique_captions=len(set(caption.values())),
               caption_tokens=dict(median=float(np.median(ntok)), p99=float(np.percentile(ntok, 99)), max=int(ntok.max()),
                                   frac_gt_33=round(float((ntok > ROMO_TOKEN_MAX).mean()), 4), frac_gt_64=round(float((ntok > 64).mean()), 4)))
    allf = np.concatenate([gt[k] for k in ids])
    res['ch140_root_height'] = dict(b_gt_mean=round(float(allf[:, 140].mean()), 4), b_gt_std=round(float(allf[:, 140].std()), 4),
                                    romo_norm_mean=round(float(nz.mean[140]), 4), romo_norm_std=round(float(nz.std[140]), 4))
    res['gt'] = dict(retrieval=retrieval(T, Mg, ids, keys_of, 'gt|' + '+'.join(a.split)),
                     MMDist_l2norm=round(float(euclidean_pairs(l2norm(T), l2norm(Mg)).mean()), 4),
                     MMDist_raw=round(float(euclidean_pairs(T, Mg).mean()), 4),
                     Diversity=round(diversity(Mg, DIV_TIMES, np.random.default_rng(1)), 4))
    grp = np.array([int(hashlib.sha256(rows[k]['group'].encode()).hexdigest(), 16) % 2 for k in ids])
    res['gt']['fid_floor_split_half_by_group'] = fid_split_half(Mg, np.where(grp == 0)[0], np.where(grp == 1)[0])
    emb = dict(sample_ids=np.array(ids), gt_motion=Mg, text=T, sent=S)
    if a.bank:
        Mb, _, _ = embed(model, BLongDS(ids, gen, caption, nz, ts), ids, batch_size=a.batch_size, tag='gen')
        res['gen'] = dict(retrieval=retrieval(T, Mb, ids, keys_of, 'gt|' + '+'.join(a.split)),
                          MMDist_l2norm=round(float(euclidean_pairs(l2norm(T), l2norm(Mb)).mean()), 4),
                          MMDist_raw=round(float(euclidean_pairs(T, Mb).mean()), 4),
                          Diversity=round(diversity(Mb, DIV_TIMES, np.random.default_rng(1)), 4),
                          FID_vs_gt=round(frechet_distance(*activation_stats(Mb), *activation_stats(Mg)), 4))
        emb['gen_motion'] = Mb
    np.savez(a.out_dir / 'emb.npz', **emb)
    res['seconds'] = round(time.time() - t0, 1)
    (a.out_dir / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ('n', 'caption_tokens', 'ch140_root_height')}, ensure_ascii=False))
    print(json.dumps(res['gt'], ensure_ascii=False)[:1500])
    if a.bank:
        print(json.dumps(res['gen'], ensure_ascii=False)[:1500])
    return 0


if __name__ == '__main__':
    sys.exit(main())
