#!/usr/bin/env python3
"""Training entry of the HumanML3D event-level evaluator (TMR structure).

Data: the HumanML3D event clip library (train + mirror_train for training, val for model selection; test is not touched), 141-D / 30 fps, clips of 40-300 frames.
**Only the data wiring changes + L_slot is added**: imports eventweaver/evaluation/tmr_train.py (standard TMR: RECIPE / build_model / training loop / per-epoch checkpoints /
zero-optimiser-step guard on val / --resume auto), replaces make_loaders with the clip version and build_model with a "TMR + L_slot" subclass, then calls its main().
  * no TMR >= 2 s filter; only clips >= 40 frames are asserted (the library's definition, fit()).
  * text = DistilBERT tokens + MPNet sentence vectors (`text_cache/`, official TMR layout, no truncation).
  * model selection = lowest val_loss (the ModelCheckpoint of tmr_train), early stopping with patience 10 epochs (this file adds EarlyStopping to the Trainer).
  * L_total = L_TMR + lambda * L_slot, lambda = 0.1; L_slot as in eventweaver/evaluation/event_tmr/slot_loss.py (per-anchor (1+K)-way cross entropy,
    positive and negative texts in one text forward, motion latents reuse m_latents of the main TMR forward); val_loss contains the TMR terms only (same selection rule for all arms).
  * L_slot temperature `--slot-tau-mode learnable` (independent and learnable, initial 0.07) or `fixed` (= 0.1).
  * lambda = 0 (E0) => no negatives read, no extra forward, no RNG consumed => equal to the standard TMR value by value.
Command-line arguments = those of tmr_train.py + --arm / --lambda-slot / --slot-tau-mode / --slot-tau0 / --patience of this file.
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from eventweaver import paths
from eventweaver.evaluation import tmr_train as TE
from eventweaver.evaluation.tmr.motion import Normalizer
from eventweaver.evaluation.tmr.tmr import TMR
from eventweaver.evaluation.event_tmr.slot_loss import load_anchor_map, slot_loss_from_logits

CLIPS = paths.data_root() / 'datasets' / 'event'   # the paper's evaluators used the pre-exclusion clips_v2d (docs/EVALUATION.md)
NEG = paths.data_root() / 'inputs' / 'event_tmr_negatives'   # scripts/build_event_tmr_negatives.py
NORM = paths.asset_dir('evaluators') / 'tmr_normalizer'
ARMS = {'E0': (), 'side': ('side',), 'manner': ('manner',), 'manner_side': ('side', 'manner'), 'side_dirlr': ('side', 'dirlr')}
MIN_FRAMES = 40
SPLITS = {'train': ('train', 'mirror_train'), 'val': ('val',)}

# filled in by main after parsing, read by make_loaders / build_model
EXT = dict(arm='E0', lambda_slot=0.0, tau_mode='learnable', tau0=0.07, patience=10, text_source=None, train_ds=None)


class ClipTMRDataset(Dataset):
    """Event clips -> the TMR evaluator's item structure (same keys as the whole-sequence dataset). sample_id = clip_id."""

    def __init__(self, part, text_source, max_frames=300):
        self.text_source = text_source
        self.nz = Normalizer(base_dir=str(NORM), eps=1e-12)
        self.ids, self.text, self.loc = [], [], []
        self.F = {}
        for sp in SPLITS[part]:
            rows = [json.loads(l) for l in open(CLIPS / sp / 'clips.jsonl')]
            off = np.load(CLIPS / sp / 'offsets.npy'); assert len(off) == len(rows), sp
            self.F[sp] = np.load(CLIPS / sp / 'feat141.npy', mmap_mode='r')
            for r, (s, e) in zip(rows, off):
                assert e - s == r['n_frames'] and MIN_FRAMES <= e - s <= max_frames, (r['clip_id'], e - s)
                self.ids.append(r['clip_id']); self.text.append(r['local_text']); self.loc.append((sp, int(s), int(e)))
        assert len(set(self.ids)) == len(self.ids), f'{part}: duplicate clip_id'
        self.n_before_filter = self.n_after_filter = len(self.ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sp, s, e = self.loc[i]
        t, se = self.text_source(self.text[i])
        return {'sample_id': self.ids[i], 'motion': self.nz(torch.from_numpy(np.asarray(self.F[sp][s:e], dtype=np.float32))),
                'text': t, 'sent': se, 'start': 0, 'length': e - s}


def make_loaders(args, text_source):
    from torch.utils.data import DataLoader
    from eventweaver.evaluation.tmr_support import collate
    tr, va = ClipTMRDataset('train', text_source, args.max_frames), ClipTMRDataset('val', text_source, args.max_frames)
    if args.limit:
        tr.ids, tr.text, tr.loc = tr.ids[:args.limit], tr.text[:args.limit], tr.loc[:args.limit]
        k = max(8, args.limit // 8); va.ids, va.text, va.loc = va.ids[:k], va.text[:k], va.loc[:k]
    EXT['text_source'], EXT['train_ds'] = text_source, tr
    model = EXT.get('model')
    if model is not None and EXT['lambda_slot'] > 0:
        model.slot_attach(tr, text_source, allow_missing=bool(args.limit))   # only a --limit smoke run may have negative anchors outside the truncated set
    dl = lambda d, sh: DataLoader(d, batch_size=args.batch_size, shuffle=sh, num_workers=args.workers, collate_fn=collate,
                                  drop_last=sh, persistent_workers=bool(args.workers))
    filt = {'train_before_filter': tr.n_before_filter, 'train_after_filter': tr.n_after_filter, 'val_before_filter': va.n_before_filter,
            'val_after_filter': va.n_after_filter, 'min_seconds': MIN_FRAMES / 30, 'filtered': True}
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / 'data_report.json').write_text(json.dumps(dict(
        dataset='HumanML3D event clips (Judge J141V3_D5ESC2 windows)', clips=str(CLIPS), splits=SPLITS, n_train=len(tr), n_val=len(va),
        min_frames=MIN_FRAMES, note='no TMR >= 2 s filter; filtered=True refers to the library\'s own >= 40-frame minimum',
        arm=EXT['arm'], slots=ARMS[EXT['arm']], lambda_slot=EXT['lambda_slot'], slot_tau_mode=EXT['tau_mode'], slot_tau0=EXT['tau0'],
        anchor_stats=getattr(model, 'slot_stats', None) if model is not None else None,
        normalizer=str(NORM)), ensure_ascii=False, indent=1))
    return dl(tr, True), dl(va, False), len(tr), len(va), filt


class TMRSlot(TMR):
    """Standard TMR + L_slot. With lambda = 0, compute_loss is exactly the TMR one (no new branch is entered)."""

    def slot_setup(self, lambda_slot, tau_mode, tau0):
        self.lambda_slot, self.tau_mode = float(lambda_slot), tau_mode
        if lambda_slot > 0:
            if tau_mode == 'learnable':
                self.slot_log_inv_tau = torch.nn.Parameter(torch.tensor(math.log(1.0 / tau0)))
            else:
                self.register_buffer('slot_log_inv_tau', torch.tensor(math.log(1.0 / 0.1)))
        self.slot_amap, self.slot_row = None, None

    def slot_attach(self, ds, text_source, allow_missing=False):
        mans = [NEG / f'{s}_{p}.jsonl' for s in ARMS[EXT['arm']] for p in ('train', 'mirror_train')]
        self.slot_amap, self.slot_stats = load_anchor_map(mans, ds.ids, ds.text, allow_missing=allow_missing)
        self.slot_row = {c: i for i, c in enumerate(ds.ids)}
        self.slot_texts, self.slot_src = ds.text, text_source

    def _encode_texts(self, txt):
        from eventweaver.evaluation.tmr_support import collate
        items = []
        for t in txt:
            x, s = self.slot_src(t)
            items.append({'sample_id': t, 'motion': torch.zeros(1, 141), 'text': x, 'sent': s, 'start': 0, 'length': 1})
        b = collate(items)['text_x_dict']
        b = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in b.items()}
        return self.encode(b, modality='text')                         # same mode as the text forward of compute_loss (sampling during training)

    def compute_loss(self, batch, return_all=False):
        losses, t_lat, m_lat = super().compute_loss(batch, return_all=True)
        if self.lambda_slot > 0 and self.training:
            assert self.slot_amap is not None, 'lambda>0 but no negatives loaded'
            txt, groups = [], []
            for b, cid in enumerate(batch['sample_id']):
                negs = self.slot_amap.get(self.slot_row[cid])
                if negs:
                    groups.append((b, len(txt), 1 + len(negs)))
                    txt.append(self.slot_texts[self.slot_row[cid]]); txt.extend(e['neg_text'] for e in negs)
            if groups:                                                  # no eligible anchor => no text forward
                te = F.normalize(self._encode_texts(txt), dim=-1); me = F.normalize(m_lat, dim=-1)
                scale = self.slot_log_inv_tau.exp()
                lg = [scale * (te[s:s + n] @ me[mi]) for mi, s, n in groups]
                losses['slot'] = slot_loss_from_logits(lg)
                losses['loss'] = losses['loss'] + self.lambda_slot * losses['slot']
                losses['slot_tau'] = (1.0 / scale).detach()
        if return_all:
            return losses, t_lat, m_lat
        return losses


_orig_build = TE.build_model


def build_model():
    m = _orig_build()
    m.__class__ = TMRSlot                                               # structure and RECIPE unchanged; only compute_loss differs
    m.slot_setup(EXT['lambda_slot'], EXT['tau_mode'], EXT['tau0'])
    EXT['model'] = m
    return m


def _patch_trainer():
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping
    Orig = pl.Trainer

    class Trainer(Orig):
        def __init__(self, *a, callbacks=None, **k):
            cb = list(callbacks or []) + [EarlyStopping(monitor='val_loss_epoch', mode='min', patience=EXT['patience'])]
            super().__init__(*a, callbacks=cb, **k)
    pl.Trainer = Trainer


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--arm', choices=sorted(ARMS), required=True)
    ap.add_argument('--lambda-slot', type=float, default=None, help='default: E0 = 0, others = 0.1')
    ap.add_argument('--slot-tau-mode', choices=['learnable', 'fixed'], required=True)
    ap.add_argument('--slot-tau0', type=float, default=0.07)
    ap.add_argument('--patience', type=int, default=10)
    a, rest = ap.parse_known_args()
    lam = a.lambda_slot if a.lambda_slot is not None else (0.0 if a.arm == 'E0' else 0.1)
    if (a.arm == 'E0') != (lam == 0):
        raise SystemExit(f'--arm {a.arm} is inconsistent with lambda={lam}')
    EXT.update(arm=a.arm, lambda_slot=lam, tau_mode=a.slot_tau_mode, tau0=a.slot_tau0, patience=a.patience)
    TE.make_loaders, TE.build_model = make_loaders, build_model
    _patch_trainer()
    sys.argv = [sys.argv[0]] + rest
    return TE.main()


if __name__ == '__main__':
    sys.exit(main())
