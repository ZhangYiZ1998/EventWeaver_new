#!/usr/bin/env python3
"""Training of one ruler. Only the data wiring is new: model / loss / optimiser / model selection (lowest val_loss) /
per-epoch checkpoints / zero-optimiser-step guard on val / --resume auto come from eventweaver/evaluation/tmr_train.py
(the TMR recipe), early stopping (patience) and the standard TMR arm E0 (lambda_slot = 0) from
eventweaver/evaluation/event_tmr/train.py. This file provides the ruler dataset and make_loaders.
  --ruler frankenmotion: clips_frankenmotion, 40-300 frames
  --ruler eventweaver:   clips_eventweaver, 40-300 frames
  --ruler sequence:      sequences (caption_label), <= 601 frames, train / val only >= 60 frames (as the HumanML3D
                         whole-sequence TMR)
train = train + mirror_train, val for model selection, test untouched. Normalisation = rulers/normalizer.
Command line = the tmr_train.py arguments + --ruler / --patience / --lib; --max-frames must equal the ruler's limit
(300 / 601). The paper trains seeds 0 and 1 with --epochs 100 --batch-size 32 --resume auto.
Per epoch, CUDA peak memory and epoch time are appended to <out-dir>/gpu_mem.jsonl (logging only).
usage: python -m experiments.frankenmotion_substitution.rulers.train --ruler frankenmotion --out-dir DIR
       --text-cache <rulers>/text_cache --max-frames 300 [--epochs 100 --batch-size 32 --seed 0 --resume auto ...]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from eventweaver.evaluation.event_tmr import train as ET
from eventweaver.evaluation.tmr.motion import Normalizer
from experiments.frankenmotion_substitution.rulers import common as C

TE = ET.TE
RULERS = {'F': dict(min_frames=40, max_frames=300, filter_short=False),
          'E': dict(min_frames=40, max_frames=300, filter_short=False),
          'S': dict(min_frames=60, max_frames=601, filter_short=True)}
SPLITS = {'train': ('train', 'mirror_train'), 'val': ('val',)}
CFG = {}


class RulerDataset(Dataset):
    """Same keys as event_tmr.train.ClipTMRDataset (sample_id / motion / text / sent / start / length); sample_id = clip_id."""

    def __init__(self, part, text_source, lib, norm, min_frames, max_frames, filter_short):
        self.text_source = text_source
        self.nz = Normalizer(base_dir=str(norm), eps=1e-12)
        self.ids, self.text, self.loc, self.F = [], [], [], {}
        n_all = 0
        for sp in SPLITS[part]:
            rows = [json.loads(l) for l in open(lib / sp / 'clips.jsonl')]
            off = np.load(lib / sp / 'offsets.npy')
            assert off.ndim == 2 and len(off) == len(rows), (sp, off.shape)
            self.F[sp] = np.load(lib / sp / 'feat141.npy', mmap_mode='r')
            for r, (s, e) in zip(rows, off):
                n = int(e - s)
                assert n == r['n_frames'] and n <= max_frames, (r['clip_id'], n)
                n_all += 1
                if n < min_frames:
                    assert filter_short, f"{r['clip_id']} has {n} < {min_frames} frames (event clips are >= 40 by construction)"
                    continue
                self.ids.append(r['clip_id']); self.text.append(r['local_text']); self.loc.append((sp, int(s), int(e)))
        assert len(set(self.ids)) == len(self.ids), f'{part}: repeated clip_id'
        self.n_before_filter, self.n_after_filter = n_all, len(self.ids)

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
    c = RULERS[CFG['ruler']]
    assert args.max_frames == c['max_frames'], f"--max-frames {args.max_frames} differs from the limit {c['max_frames']} of this ruler"
    kw = dict(lib=CFG['lib'], norm=CFG['norm'], min_frames=c['min_frames'], max_frames=c['max_frames'], filter_short=c['filter_short'])
    tr, va = RulerDataset('train', text_source, **kw), RulerDataset('val', text_source, **kw)
    if args.limit:
        tr.ids, tr.text, tr.loc = tr.ids[:args.limit], tr.text[:args.limit], tr.loc[:args.limit]
        k = max(8, args.limit // 8); va.ids, va.text, va.loc = va.ids[:k], va.text[:k], va.loc[:k]
    dl = lambda d, sh: DataLoader(d, batch_size=args.batch_size, shuffle=sh, num_workers=args.workers, collate_fn=collate,  # noqa: E731
                                  drop_last=sh, persistent_workers=bool(args.workers))
    filt = {'train_before_filter': tr.n_before_filter, 'train_after_filter': tr.n_after_filter, 'val_before_filter': va.n_before_filter,
            'val_after_filter': va.n_after_filter, 'min_seconds': c['min_frames'] / 30, 'filtered': True}
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / 'data_report.json').write_text(json.dumps(dict(
        ruler=CFG['ruler'], lib=str(CFG['lib']), smoke_lib=CFG['smoke'], lib_build_report=json.loads((CFG['lib'] / 'BUILD_REPORT.json').read_text()),
        splits=SPLITS, n_train=len(tr), n_val=len(va), min_frames=c['min_frames'], max_frames=c['max_frames'],
        filter_short=c['filter_short'], arm='E0', lambda_slot=0.0, patience=ET.EXT['patience'], normalizer=str(CFG['norm']),
        normalizer_manifest=json.loads((CFG['norm'] / 'MANIFEST.json').read_text()), **filt), ensure_ascii=False, indent=1))
    return dl(tr, True), dl(va, False), len(tr), len(va), filt


def _patch_mem_log(rest):
    import pytorch_lightning as pl
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--out-dir', required=True)
    out = Path(ap.parse_known_args(rest)[0].out_dir)
    Orig = pl.Trainer

    class MemCb(pl.Callback):
        def on_train_epoch_start(self, trainer, pl_module):
            self.t0 = time.time()

        def on_train_epoch_end(self, trainer, pl_module):
            cu = torch.cuda.is_available() and pl_module.device.type == 'cuda'
            rec = {'epoch': int(trainer.current_epoch), 'global_step': int(trainer.global_step),
                   'epoch_s': round(time.time() - self.t0, 1),
                   'peak_alloc_gib': round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if cu else None,
                   'peak_reserved_gib': round(torch.cuda.max_memory_reserved() / 2 ** 30, 3) if cu else None,
                   'device': torch.cuda.get_device_name() if cu else 'cpu'}
            out.mkdir(parents=True, exist_ok=True)
            with open(out / 'gpu_mem.jsonl', 'a') as f:
                f.write(json.dumps(rec) + '\n')

    class Trainer(Orig):
        def __init__(self, *a, callbacks=None, **k):
            super().__init__(*a, callbacks=list(callbacks or []) + [MemCb()], **k)
    pl.Trainer = Trainer


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--ruler', choices=sorted(C.RULERS), required=True)
    ap.add_argument('--patience', type=int, default=10)
    ap.add_argument('--lib', type=Path, default=None, help='default: $EVENTWEAVER_FM_WORK/rulers/<library of the ruler>')
    ap.add_argument('--normalizer', type=Path, default=C.root() / 'normalizer')
    ap.add_argument('--smoke-lib', action='store_true', help='CPU smoke tests only: read <lib>_smoke (built with --limit)')
    a, rest = ap.parse_known_args()
    r = C.RULERS[a.ruler]
    lib = Path(str(a.lib or C.lib_dir(r)) + ('_smoke' if a.smoke_lib else ''))
    rep = json.loads((lib / 'BUILD_REPORT.json').read_text())
    if rep['n_pass'] != rep['n_total'] or bool(rep['limit']) != a.smoke_lib:
        raise SystemExit(f"refused: {lib} build checks not all passing, or smoke library and --smoke-lib disagree "
                         f"({rep['n_pass']}/{rep['n_total']}, limit={rep['limit']})")
    CFG.update(ruler=r, lib=lib, norm=a.normalizer, smoke=a.smoke_lib)
    ET.EXT.update(arm='E0', lambda_slot=0.0, tau_mode='fixed', tau0=0.1, patience=a.patience)   # E0: standard TMR, no negatives
    TE.make_loaders, TE.build_model = make_loaders, ET.build_model
    ET._patch_trainer()
    _patch_mem_log(rest)
    sys.argv = [sys.argv[0]] + rest
    return TE.main()


if __name__ == '__main__':
    sys.exit(main())
