#!/usr/bin/env python3
"""Whole-sequence evaluator, channel H: trained from scratch on HumanML3D with the official TMR recipe.

**Only the data wiring changes**: imports eventweaver/evaluation/tmr_train.py, replaces its `make_loaders` with the whole-sequence version of this file and calls its `main()` --
model / loss / optimiser (RECIPE, checked item by item against the official TMR), training loop, model selection (lowest val_loss),
per-epoch checkpoints, the zero-optimiser-step guard on val and `--resume auto` are reused unchanged. Command-line arguments are those of tmr_train.py.
Data (the whole training set):
  train = base_train + adapt_train (all 8,766 ids of the long-sequence train split + mirrors); val = base_val + adapt_val; test is not touched.
  unit = motion segment (split, motion, start, end); train draws a random caption of the segment per sample, val takes the first by key order.
  duration filter >= 2 s (60 frames) on train / val only (as in the upstream TMR); <= 300 frames (T_max of the long sequences).
  141-D = the long-sequence feat141; normalised with the TMR evaluator's own 141-D normaliser (same preprocessing as channel R; the two channels differ only in weights).
Text cache = the long-sequence evaluation text cache (scripts/build_text_cache.py).
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from eventweaver import paths
from eventweaver.evaluation import tmr_train as TE
from eventweaver.evaluation.tmr.motion import Normalizer

DATA = paths.data_root() / 'datasets' / 'long_sequence' / 'shards'   # the research data_v2 shards
NORM = paths.asset_dir('evaluators') / 'tmr_normalizer'
SPLITS = {'train': ('base_train', 'adapt_train'), 'val': ('base_val', 'adapt_val')}
MIN_FRAMES = 60                                                             # 2.0 s × 30 fps


def load_segments(splits):
    """Returns [(seg_id, split, s, e, [captions sorted by key])]; all keys of one segment must point to identical frames."""
    segs = {}
    for sp in splits:
        off = np.load(DATA / sp / 'offsets.npy')
        rows = [json.loads(l) for l in open(DATA / sp / 'index.jsonl')]
        assert len(rows) == len(off), sp
        for r, (s, e) in zip(rows, off):
            sid = f"{sp}|{r['motion']}|{r['start']}|{r['end']}"
            assert e - s == r['length'], r['key']
            segs.setdefault(sid, dict(split=sp, s=int(s), e=int(e), keys=[]))['keys'].append((r['key'], r['caption']))
    out = []
    for sid, d in segs.items():
        d['keys'].sort()
        out.append((sid, d['split'], d['s'], d['e'], [c for _, c in d['keys']]))
    return out


class BLongTMRDataset(Dataset):
    def __init__(self, part, text_source, mode, max_frames=300):
        self.text_source, self.mode = text_source, mode
        self.nz = Normalizer(base_dir=str(NORM), eps=1e-12)
        segs = load_segments(SPLITS[part])
        self.n_before_filter = len(segs)
        L = np.array([e - s for _, _, s, e, _ in segs])
        assert L.max() <= max_frames, f'{part} has a segment of length {L.max()} > {max_frames}'
        segs = [x for x, l in zip(segs, L) if l >= MIN_FRAMES]
        self.n_after_filter, self.min_seconds, self.filtered_by_duration = len(segs), MIN_FRAMES / 30, True
        self.ids = [x[0] for x in segs]; self.seg = {x[0]: x[1:] for x in segs}
        self.F = {sp: np.load(DATA / sp / 'feat141.npy', mmap_mode='r') for sp in SPLITS[part]}

    def __len__(self):
        return len(self.ids)

    def caption_of(self, sid):
        caps = self.seg[sid][3]
        return caps[np.random.randint(len(caps))] if self.mode == 'train' else caps[0]

    def __getitem__(self, i):
        sid = self.ids[i]; sp, s, e, _ = self.seg[sid]
        f = np.asarray(self.F[sp][s:e], dtype=np.float32)
        t, se = self.text_source(self.caption_of(sid))
        return {'sample_id': sid, 'motion': self.nz(torch.from_numpy(f)), 'text': t, 'sent': se, 'start': 0, 'length': e - s}


def make_loaders(args, text_source):
    from torch.utils.data import DataLoader
    from eventweaver.evaluation.tmr_support import collate
    tr = BLongTMRDataset('train', text_source, 'train', args.max_frames)
    va = BLongTMRDataset('val', text_source, 'eval', args.max_frames)
    if args.limit:
        tr.ids = tr.ids[: args.limit]; va.ids = va.ids[: max(8, args.limit // 8)]
    dl = lambda d, sh: DataLoader(d, batch_size=args.batch_size, shuffle=sh, num_workers=args.workers, collate_fn=collate,
                                  drop_last=sh, persistent_workers=bool(args.workers))
    filt = {'train_before_filter': tr.n_before_filter, 'train_after_filter': tr.n_after_filter,
            'val_before_filter': va.n_before_filter, 'val_after_filter': va.n_after_filter,
            'min_seconds': tr.min_seconds, 'filtered': True}
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / 'data_report.json').write_text(json.dumps(dict(
        data=str(DATA), splits=SPLITS, unit='motion segment (split, motion, start, end)', text='HumanML3D caption (train: one drawn at random / val: the first)',
        normalizer=str(NORM), n_train=len(tr), n_val=len(va), **filt), ensure_ascii=False, indent=1))
    return dl(tr, True), dl(va, False), len(tr), len(va), filt


TE.make_loaders = make_loaders

if __name__ == '__main__':
    sys.exit(TE.main())
