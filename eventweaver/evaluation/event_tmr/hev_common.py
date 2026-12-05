"""Subset of the paper's hev_common.py used by event-level TMR scoring: CLIPS, SLOT_EXTRA, TEXT_CACHE, _Cat, _TXT, encode_motions, encode_texts, gt_feats, load_tmr, normalizer, text_source."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from eventweaver import paths as _paths


CLIPS = _paths.data_root() / 'datasets/event'   # paper data view: <split>/clips.jsonl + feat141.npy + offsets.npy


TEXT_CACHE = _paths.data_root() / 'inputs/event_tmr_text_cache'   # scripts/build_text_cache.py over event_tmr/texts.py


SLOT_EXTRA = {'slot_log_inv_tau'}


def load_tmr(ckpt):
    """Load a Lightning checkpoint into the standard TMR structure; an L_slot arm may only add slot_log_inv_tau."""
    from eventweaver.evaluation.tmr_support import build_model
    m = build_model()
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)
    sd = sd.get('state_dict', sd)
    miss, unexp = m.load_state_dict({k: v for k, v in sd.items() if k not in SLOT_EXTRA}, strict=True), set(sd) - set(m.state_dict())
    assert unexp <= SLOT_EXTRA, f'{ckpt}: unexpected keys {sorted(unexp)[:5]}'
    m.eval()
    return m, dict(extra_keys=sorted(unexp), slot_tau=(float(1 / sd['slot_log_inv_tau'].exp()) if 'slot_log_inv_tau' in sd else None))


class _Cat:
    def __init__(self):
        from eventweaver.evaluation.tmr_support import CachedTextSource
        self.src = CachedTextSource(TEXT_CACHE)


_TXT = None


def text_source():
    global _TXT
    if _TXT is None:
        _TXT = _Cat().src
    return _TXT


@torch.no_grad()
def encode_texts(model, texts, bs=256):
    from eventweaver.evaluation.tmr_support import collate
    src = text_source(); out = []
    for i in range(0, len(texts), bs):
        items = []
        for t in texts[i:i + bs]:
            x, s = src(t); items.append({'sample_id': t, 'motion': torch.zeros(1, 141), 'text': x, 'sent': s, 'start': 0, 'length': 1})
        out.append(model.encode(collate(items)['text_x_dict'], modality='text', sample_mean=True))
    return F.normalize(torch.cat(out), dim=-1).numpy()


@torch.no_grad()
def encode_motions(model, feats, bs=256):
    """feats: list of (T, 141) arrays, already normalised with the evaluator's 141-D normaliser."""
    out = []
    for i in range(0, len(feats), bs):
        g = feats[i:i + bs]; T = max(len(f) for f in g)
        x = torch.zeros(len(g), T, 141); mask = torch.zeros(len(g), T, dtype=torch.bool)
        for j, f in enumerate(g):
            x[j, :len(f)] = f; mask[j, :len(f)] = True
        out.append(model.encode({'x': x, 'mask': mask, 'length': [len(f) for f in g]}, modality='motion', sample_mean=True))
    return F.normalize(torch.cat(out), dim=-1).numpy()


def normalizer():
    from eventweaver.evaluation.tmr.motion import Normalizer
    return Normalizer(base_dir=str(_paths.asset_dir('evaluators') / 'tmr_normalizer'), eps=1e-12)


def gt_feats(gt, nz):
    """Old ClipSet rows -> normalised 141-D (read from the library's feat141 + offsets, the training source)."""
    import json
    loc = {}
    for sp in ('train', 'mirror_train', 'val', 'test'):
        rows = [json.loads(l) for l in open(CLIPS / sp / 'clips.jsonl')]; off = np.load(CLIPS / sp / 'offsets.npy')
        Fm = np.load(CLIPS / sp / 'feat141.npy', mmap_mode='r')
        for r, (s, e) in zip(rows, off):
            loc[r['clip_id']] = (Fm, int(s), int(e))
    out = []
    for r in gt.rows:
        Fm, s, e = loc[r['clip_id']]; f = np.asarray(Fm[s:e], np.float32)
        assert len(f) == r['n_frames'], r['clip_id']
        out.append(nz(torch.from_numpy(f)))
    return out
