"""Subset of the paper's eval_a1_arms.py used by event-level TMR scoring: BankSet, boot, per_event."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from eventweaver.evaluation.event_tmr.train_event_eval141 import ClipSet
from eventweaver.evaluation.event_tmr.metrics import calculate_R_precision
from eventweaver.evaluation.event_tmr.metrics import calculate_matching_score


class BankSet:
    """A generated bank presented with the GT set's rows/texts, so batching is identical.

    Only the motion array differs from ``gt``; ``text`` / ``ident`` / ``rows`` are the GT ones, which is
    what makes the arms paired and the retrieval query side identical.
    """

    def __init__(self, gt: ClipSet, npz: Path):
        d = np.load(npz, allow_pickle=True)
        ids = [str(x) for x in d['sample_ids']]
        want = [r['clip_id'] for r in gt.rows]
        assert sorted(ids) == sorted(want), f'{npz.name}: sample_ids and GT clip_ids are not the same set'
        pos = {s: i for i, s in enumerate(ids)}
        self.order = np.array([pos[s] for s in want], dtype=np.int64)   # bank row -> GT order
        self.feat, self.lens = d['feat141'], d['lengths']
        self.rows, self.text, self.ident = gt.rows, gt.text, gt.ident
        for i, r in enumerate(gt.rows):                                  # lengths must equal GT, otherwise it is not the same event
            assert int(self.lens[self.order[i]]) == int(r['n_frames']), f"{r['clip_id']} length mismatch"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i: int):
        j = int(self.order[i])
        return np.asarray(self.feat[j, :int(self.lens[j])]), self.text[i], self.rows[i]


def per_event(te, me, full):
    """Per-event R@1 hit and matching distance, laid out at the event's own index."""
    n = te.shape[0]
    hit = np.full(n, np.nan); dist = np.full(n, np.nan)
    for g in full:
        gi = np.asarray(g, np.int64)
        mat = np.asarray(calculate_R_precision(te[gi], me[gi], top_k=3, sum_all=False), dtype=np.float64)
        hit[gi] = mat[:, 0]
        dist[gi] = calculate_matching_score(te[gi], me[gi])
    return hit, dist


def boot(delta, motions, n_boot, seed):
    """Cluster bootstrap over the original long motion id. Returns mean and 95% CI."""
    ok = ~np.isnan(delta)
    delta, motions = delta[ok], np.asarray(motions)[ok]
    uniq = np.unique(motions)
    idx = {m: np.where(motions == m)[0] for m in uniq}
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals[b] = float(np.mean(np.concatenate([delta[idx[m]] for m in pick])))
    vals.sort()
    return {'mean': float(delta.mean()), 'n': int(ok.sum()), 'n_clusters': int(len(uniq)),
            'ci95': [float(vals[int(0.025 * n_boot)]), float(vals[min(n_boot - 1, int(0.975 * n_boot))])]}
