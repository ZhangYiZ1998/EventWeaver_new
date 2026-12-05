"""Subset of the paper's train_event_eval141.py used by event-level TMR scoring: ClipSet, SLOTS, batches."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
from eventweaver.evaluation.event_tmr.eval_event_metrics import build_randomized_identity_batches
from eventweaver.evaluation.event_tmr.eval_event_metrics import event_text_or_fallback


SLOTS = ('direction', 'body_parts', 'effector', 'manner', 'target_relation', 'target', 'side')


class ClipSet(Dataset):
    """One split of an event clip library (optionally joined with the mirror directory, train only)."""

    def __init__(self, split: str, root: Path, mirror: Path | None = None,
                 trim: float = 0.0, trim_min: int = 16, seed: int = 0):
        self.trim, self.trim_min = float(trim), int(trim_min)   # trim for train only
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.rows, self.banks, self.bank_of, self.off = [], [], [], []
        for d, tag in ((root / split, 'base'), (mirror, 'mirror') if mirror else (None, None)):
            if d is None:
                continue
            rows = [json.loads(l) for l in open(d / 'clips.jsonl')]
            offs = np.load(d / 'offsets.npy')
            # convention of the library builder: shape (N,2), each row a half-open [start, end)
            assert offs.shape == (len(rows), 2), f'{d}: offsets {offs.shape}, expected ({len(rows)},2)'
            bank = np.load(d / 'feat141.npy', mmap_mode='r')
            assert int(offs[-1, 1]) == bank.shape[0], \
                f'{d}: offsets end {int(offs[-1,1])} != feat141 rows {bank.shape[0]}'
            bi = len(self.banks)
            self.banks.append(bank)
            for i, r in enumerate(rows):
                r['_tag'] = tag
                self.rows.append(r); self.bank_of.append(bi)
                self.off.append((int(offs[i, 0]), int(offs[i, 1])))
        self.ident = [f"{r['verb']}::{r['sample_id']}" for r in self.rows]
        self.clip_ids = [r['clip_id'] for r in self.rows]
        self.text = [str(r['local_text'] or '') for r in self.rows]
        assert all(self.text), 'local_text must not be empty (it is the InfoNCE positive)'

    def __len__(self): return len(self.rows)

    def set_epoch(self, ep: int):
        """The crop random stream is re-derived from (seed, epoch) -- after a segmented resume, the crops of epoch ep equal those of uninterrupted training value by value.
        (Before, the rng was created once from seed at construction, so a resume replayed the crop sequence of epoch 0.)"""
        self.rng = np.random.default_rng([self.seed, int(ep)])

    def __getitem__(self, i: int):
        a, b = self.off[i]
        x = np.asarray(self.banks[self.bank_of[i]][a:b])
        r = self.rows[i]
        assert x.shape == (r['n_frames'], 141), f"{r['clip_id']}: {x.shape} != ({r['n_frames']},141)"
        if self.trim > 0.0 and x.shape[0] > self.trim_min:
            # The released recipe has `RANDOM_TRIM_RATIO: 0.1`, but the original trainer no longer exists
            #    (no .py consumer of EVENT_CACHE_TRAIN / DEDUP_TEXT_IN_BATCH could be found),
            #    so the exact convention of "how much to crop and from which end" cannot be verified. This implementation is
            #    a stated assumption: in total t ~ U{0, floor(ratio*T)} frames are cut, split at random between start and end,
            #    keeping at least trim_min frames. All arms share it => paired comparisons are not affected.
            T = x.shape[0]
            t = int(self.rng.integers(0, int(self.trim * T) + 1))
            t = min(t, T - self.trim_min)
            if t > 0:
                h = int(self.rng.integers(0, t + 1))
                x = x[h:T - (t - h)]
        return x, self.text[i], r

    # rows view needed by the evaluation side (event_text_or_fallback reads event_text/caption)
    def eval_rows(self):
        return [{'verb': r['verb'], 'name': r['sample_id'], 'event_text': t,
                 'n_slots': sum(1 for k in SLOTS if r['slots'].get(k))}
                for r, t in zip(self.rows, self.text)]


def batches(ds, bs, seed, *, full_only: bool = False, min_size: int = 1):
    """verb::name and local_text unique within a batch -- the implementation of the evaluation side.

    `full_only` is required for **training**, for a measured reason (epoch 0 of a training run):
    the greedy batching produces 2,963 batches on this dataset, **1,608 of size 1**,
    1,712 of size <= 2 (57.8% of all batches), and only 1,249 full batches (which cover 97.6% of the samples).
    Cause: samples whose `local_text` occurs more often than there are full batches can only form batches alone.
    **InfoNCE with size 1 applies `cross_entropy` to 1x1 logits, which is always log(1)=0
    => loss and gradient are exactly 0**. Three consequences, all measured:
      (1) the p50 of `grad_norm` drops to 0.000;
      (2) the logged `train_loss` is diluted by 1,608 zeros (1.1303 corresponds to a true value of about 2.68);
      (3) 54% of the iterations do nothing.
    Small batches also make the contrastive task much easier (gallery == batch size), an inconsistent convention.
    => training uses full batches only (reseeded every epoch, so the dropped 2.4% differ per epoch and are all seen over time).
    Encoding / evaluation are not affected: they need no negatives, partial batches are used, and retrieval takes full batches only anyway.
    """
    gs = build_randomized_identity_batches(
        ds.ident, batch_size=bs, seed=seed,
        extra_unique_keys=[str(event_text_or_fallback(r)).strip() for r in ds.eval_rows()])
    if full_only:
        gs = [g for g in gs if len(g) == bs]
        assert gs, f'no full batch at batch_size={bs} ({len(ds)} samples)'
    elif min_size > 1:
        gs = [g for g in gs if len(g) >= min_size]
    return gs
