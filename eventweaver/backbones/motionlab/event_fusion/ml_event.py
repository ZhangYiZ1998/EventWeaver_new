"""MotionLab + EventWeaver: the original MotionLab denoiser (unchanged) + the input-side event fusion of EventWeaver, attached at ``noisy_motion_embed``.

Design:
- MotionLab has one whole-body 141-D token per frame; the part events ``[B,T,6,768]`` are concatenated part-major into 4608 dimensions, 0 for parts without events, no extra marker;
  ``h = MLP(cat(noisy_motion_embed(x), event_4608))``, MLP = Linear(512+4608->512) . GELU . Linear(512->512), xavier + zero bias, no residual,
  fused once before the first joint attention block (as the input_fusion of eventweaver/backbones/part_latent/event_fusion/model.py).
- Per-frame event compilation -- the same rule as ``compile_conditions`` (several events of one part in one frame are averaged, 0 without events, sorted by event_id),
  only without the 4-frame averaging (MotionLab has no VAE and no temporal compression). Averaging the per-frame result over every 4 frames equals the latent compilation.
- Event texts as in the part-latent model (frozen DistilBERT token mean of local_text, the same text cache; the text_cond.py of both runtimes has the same sha).
- CFG: caption and events are dropped together in the same per-sample draw. The draw is still the same ``torch.rand`` of the original ``MotionLabModel._text``
  (eventweaver/backbones/motionlab/model.py ``_text``); only its result is recorded for the fusion layer; in generation the unconditional branch uses force_mask and the events become 0.

Runtime isolation: the part-latent model and MotionLab each have their own runtime whose ``setup()`` calls are mutually exclusive, so this module **does not import** data.py / baseline.py of the fusion package
(they would pull in the part-latent runtime); it imports only the runtime-independent ``eventweaver/fusion/conditions.py``, and takes ``adapt_event`` from the source of the fusion data.py via AST and executes the original function
(no copied text; the MANIFEST checks the sha of data.py). The event / caption pairing loop follows ``FusionDataset.__init__`` (its coverage statistics were checked to be identical item by item).

To avoid clashes with model.py / baseline.py / train.py of the MotionLab and part-latent directories, the files of this component are prefixed, and dependent components are loaded by path.
"""
from __future__ import annotations

import ast
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from eventweaver import paths as _paths

HERE = Path(__file__).resolve().parent
PROJECT = _paths.REPO_ROOT
E1_DIR = _paths.PKG / 'backbones/part_latent/event_fusion'   # adapt_event is taken from its data.py


from eventweaver.backbones.motionlab import baseline as MLB  # caption-only MotionLab component (read-only reuse)
MLB.setup()
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from eventweaver.fusion.conditions import PART_ORDER, EventCondition, map_parts, compile_conditions  # noqa: E402

F = MLB.F
settings, text_cache = MLB.settings, MLB.text_cache
MLM = MLB.model_class()                                                   # MotionLabModel / MotionLabConfig


def fusion_settings():
    return json.loads((HERE / 'config.json').read_text())


def _e1_function(name):
    """Take the original function from the source of the fusion data.py via AST and execute it (no copied text; the MANIFEST checks the file's sha)."""
    path = E1_DIR / 'data.py'
    tree = ast.parse(path.read_text())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(fn) != 1:
        raise ValueError(f'expected exactly one {name} in the fusion data.py')
    ns = {'EventCondition': EventCondition, 'map_parts': map_parts}
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(path), 'exec'), ns)
    return ns[name]


adapt_event = _e1_function('adapt_event')


# ---------------------------------------------------------------- per-frame compilation
def compile_frame_weights(events, lengths, padded_frames):
    """Same rule and same checks as compile_conditions, but per frame: returns per-frame weights; the features are multiplied with the text vectors on the device.

    Returns a dict: weights [B,T,6,E] (mean weight of each event for each part in each frame, E = maximum number of events in the batch, at least 1),
    order (original indices of each sample after sorting by event_id), event_mask [B,T,6], valid [B,T], conflicts [B,T,6].
    """
    if padded_frames <= 0 or not events or len(events) != len(lengths):
        raise ValueError('Batch schedule and length counts differ')
    n_ev = max(1, max(len(s) for s in events))
    weights = torch.zeros(len(events), padded_frames, len(PART_ORDER), n_ev)
    known = torch.zeros(len(events), padded_frames, len(PART_ORDER), dtype=torch.bool)
    valid = torch.zeros(len(events), padded_frames, dtype=torch.bool)
    conflicts = torch.zeros_like(known)
    orders = []
    for b, (schedule, length) in enumerate(zip(events, lengths)):
        if not isinstance(length, int) or not 0 < length <= padded_frames or length % 4:
            raise ValueError('Effective motion length must be positive and divisible by four')
        if len({e.event_id for e in schedule}) != len(schedule):
            raise ValueError('Duplicate event_id: cannot silently double-weight an event')
        valid[b, :length] = True
        order = sorted(range(len(schedule)), key=lambda j: schedule[j].event_id)
        orders.append(order)
        if not schedule:
            continue
        active = torch.zeros(padded_frames, len(PART_ORDER), len(schedule))
        for j, idx in enumerate(order):
            event = schedule[idx]
            if event.end > length:
                raise ValueError('Event extends beyond the effective caption motion')
            for part in event.parts:
                active[event.start:event.end, PART_ORDER.index(part), j] = 1
        counts = active.sum(-1)
        weights[b, :, :, :len(schedule)] = active / counts.clamp_min(1)[..., None]
        known[b] = counts.gt(0)
        conflicts[b] = counts.gt(1)
    return {'weights': weights, 'order': orders, 'event_mask': known, 'valid': valid, 'conflicts': conflicts}


def pack_vectors(vectors, orders, n_ev, text_dim=768):
    """List of [N_b,768] -> [B,E,768], in the same order as compile_frame_weights."""
    out = torch.zeros(len(vectors), n_ev, text_dim)
    for b, (v, order) in enumerate(zip(vectors, orders)):
        if v.shape != (len(order), text_dim) or v.device.type != 'cpu':
            raise ValueError('Frozen event vectors must be CPU [N,text_dim]')
        if not torch.isfinite(v).all():
            raise ValueError('Nonfinite frozen text feature')
        if order:
            out[b, :len(order)] = v[order].float()
    return out


def frame_features(weights, vectors):
    """[B,T,6,E] x [B,E,768] -> [B,T,6,768] (the same multiplication as the einsum of the latent compilation, only per frame).

    The latent compilation runs in fp32 on CPU; here it runs on the device with autocast explicitly off to stay fp32 (cast with the tokens at concatenation, as there)."""
    with torch.autocast(device_type=weights.device.type, enabled=False):
        return torch.einsum('btpe,bed->btpd', weights.float(), vectors.float())


# ---------------------------------------------------------------- data
class EventFrameDataset(MLB.BaselineDataset):
    """MotionLab FullSeq data + the same Oracle event pairing as the part-latent model (loop body as FusionDataset.__init__)."""

    def __init__(self, unit, split, cache, overfit_n=0):
        if unit != 'fullseq':
            raise ValueError('D1 trains full sequences, not event crops')
        super().__init__(unit, split, cache, overfit_n)
        masters = {r['sample_id']: r for r in self.raw.rows}
        self.events = {r['key']: [] for r in self.rows}
        self.coverage = Counter(samples=len(self.rows))
        all_ids = set()
        for sp in ([split, 'mirror_train'] if split == 'train' else [split]):
            for row in map(json.loads, (F / f'datasets/event/{sp}/clips.jsonl').open()):
                if row['master_key'] not in masters:
                    raise ValueError('Event annotation references another split or missing Caption')
                if row['clip_id'] in all_ids:
                    raise ValueError('Duplicate source event_id')
                all_ids.add(row['clip_id'])
                if row['master_key'] not in self.events:
                    continue
                event = adapt_event(row, masters[row['master_key']])
                self.events[row['master_key']].append(event)
                self.coverage.update(events=1, windows_clipped=int(event.provenance['window_clipped_to_caption']),
                                     events_without_parts=int(not event.parts),
                                     events_with_slots=int(bool(event.provenance['slots'])))
                if event.provenance['unsupported_parts']:
                    self.coverage['events_with_unsupported_parts'] += 1
        texts = sorted({e.text for row in self.events.values() for e in row})
        self.event_text_rows = dict(zip(texts, cache.rows_for(texts)))
        self.coverage['samples_without_events'] = sum(not row for row in self.events.values())
        self.coverage['samples_without_part_condition'] = sum(not any(e.parts for e in row) for row in self.events.values())
        self.coverage['caption_text_events'] = sum(len(masters[key].get('events', [])) for key in self.events)

    @lru_cache(maxsize=4096)
    def pooled(self, text):
        return self.cache.emb_row(self.event_text_rows[text]).mean(0)       # as eventweaver/backbones/part_latent/event_fusion/data.py:86

    def __getitem__(self, i):
        item = super().__getitem__(i)
        events = self.events[item['sample_id']]
        item['events'] = events
        vectors = np.stack([self.pooled(e.text) for e in events]) if events else np.zeros((0, 768), np.float32)
        item['event_vectors'] = torch.from_numpy(vectors.copy())
        return item


def collate(items, contract):
    batch = MLB.collate(items, contract)
    lengths = [int(it['length']) for it in items]
    w = compile_frame_weights([it['events'] for it in items], lengths, batch['t_pad'])
    if not torch.equal(w['valid'].sum(1), batch['valid_frames']):
        raise ValueError('Event compiler and MotionLab disagree on effective Motion length')
    batch['event_weights'] = w['weights']
    batch['event_vectors'] = pack_vectors([it['event_vectors'] for it in items], w['order'], w['weights'].shape[-1])
    batch['event_mask'] = w['event_mask']
    return batch


# ---------------------------------------------------------------- model
class EventInputFusion(nn.Module):
    """Replacement of the original ``noisy_motion_embed``: after the original Linear(141->512), concatenates the 4608-D part event features and returns to 512 with a two-layer MLP."""

    def __init__(self, base: nn.Linear, event_dim: int, n_parts: int, hidden: int):
        super().__init__()
        self.base = base
        width = base.out_features
        self.event_dim, self.n_parts = event_dim, n_parts
        self.input_fusion = nn.Sequential(nn.Linear(width + n_parts * event_dim, hidden), nn.GELU(), nn.Linear(hidden, width))
        for module in self.input_fusion:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        self._step = None

    def forward(self, x):
        step = self._step
        if step is None or step.get('drop') is None:
            raise RuntimeError('noisy_motion_embed called without event context / CFG draw')
        b, tp, _ = x.shape
        feat, mask, valid, drop = step['features'], step['mask'], step['valid'], step['drop']
        if feat.shape[0] != b or feat.shape[1] < tp or valid.shape != (b, tp) or drop.shape != (b,):
            raise ValueError('event context does not match the batch / time length of the input')
        keep = mask[:, :tp] & valid[..., None] & ~drop[:, None, None]
        local = torch.where(keep[..., None], feat[:, :tp], torch.zeros_like(feat[:, :tp]))
        if not torch.isfinite(local).all():
            raise ValueError('non-finite event features at valid, kept positions')
        local = local.reshape(b, tp, self.n_parts * self.event_dim)            # part-major, dimension-minor
        h = self.base(x)
        return self.input_fusion(torch.cat((h, local.to(h.dtype)), -1))


class MotionLabEventModel(MLM.MotionLabModel):
    def __init__(self, cfg=None, event_dim=768, fusion_hidden=512):
        super().__init__(cfg)
        self.event_dim = event_dim
        self.denoiser.noisy_motion_embed = EventInputFusion(self.denoiser.noisy_motion_embed, event_dim, len(PART_ORDER), fusion_hidden)
        self._event_ctx = None

    @property
    def fusion(self):
        return self.denoiser.noisy_motion_embed

    def _text(self, conds, mask, force_mask=False):
        """Same branch and same torch.rand as MotionLabModel._text; additionally records whether each sample was dropped (events are dropped with it)."""
        valid = mask.to(device=conds.device, dtype=torch.bool)
        b = conds.shape[0]
        if force_mask:
            valid = torch.zeros_like(valid); drop = torch.ones(b, dtype=torch.bool, device=conds.device)
        elif self.training and self.cfg.cond_mask_prob:
            keep = torch.rand(conds.shape[0], 1, device=conds.device) >= self.cfg.cond_mask_prob
            valid = valid & keep; drop = ~keep[:, 0]
        else:
            drop = torch.zeros(b, dtype=torch.bool, device=conds.device)
        if self.fusion._step is None:
            raise RuntimeError('_text called outside forward_step')
        self.fusion._step['drop'] = drop
        order = torch.argsort((~valid).long(), dim=1, stable=True)
        packed = conds.gather(1, order[..., None].expand(-1, -1, conds.shape[-1]))
        packed_valid = valid.gather(1, order)
        return torch.where(packed_valid[..., None], packed, torch.zeros_like(packed)), valid.sum(1)

    @contextmanager
    def _conditions(self, weights, vectors, mask):
        if self._event_ctx is not None:
            raise RuntimeError('nested event context')
        if (weights.ndim != 4 or weights.shape[2] != len(PART_ORDER) or vectors.shape != (weights.shape[0], weights.shape[3], self.event_dim)
                or mask.shape != weights.shape[:3] or mask.dtype != torch.bool):
            raise ValueError(f'event condition shape mismatch: w {tuple(weights.shape)} v {tuple(vectors.shape)} m {tuple(mask.shape)}')
        self._event_ctx = (frame_features(weights, vectors), mask)
        try:
            yield
        finally:
            self._event_ctx = None

    def forward_step(self, x, t, conds, conds_mask, attention_mask, force_mask=False):
        if self._event_ctx is None:
            raise RuntimeError('no event context: training / generation must pass event conditions (all zeros when there are no events)')
        feat, mask = self._event_ctx
        if feat.shape[0] != x.shape[0] or feat.shape[1] < x.shape[1] or feat.device != x.device or mask.device != x.device:
            raise ValueError('event condition does not match the batch / time / device of the input')
        self.fusion._step = dict(features=feat, mask=mask, valid=attention_mask.to(device=x.device, dtype=torch.bool), drop=None)
        try:
            return super().forward_step(x, t, conds, conds_mask, attention_mask, force_mask=force_mask)
        finally:
            self.fusion._step = None

    def forward(self, motions, conds, conds_mask, m_lens, event_weights, event_vectors, event_mask):
        with self._conditions(event_weights, event_vectors, event_mask):
            return super().forward(motions, conds, conds_mask, m_lens)

    @torch.no_grad()
    def generate(self, conds, conds_mask, motion_lens, cond_scale=1.0, *, event_weights, event_vectors, event_mask):
        if event_weights.shape[0] != conds.shape[0]:
            raise ValueError('event batch does not match the caption batch')
        with self._conditions(event_weights, event_vectors, event_mask):
            return super().generate(conds, conds_mask, motion_lens, cond_scale)


def build_model():
    fs = fusion_settings()
    return MotionLabEventModel(MLM.MotionLabConfig(**settings()['backbone']), fs['event_dim'], fs['fusion_hidden'])


# ---------------------------------------------------------------- component identity
def component_fingerprint():
    """sha256 over this component's source files (recorded in checkpoints written by this release)."""
    return _paths.source_fingerprint(HERE)


def verify_component():
    """Checkpoint identity is verified by file sha256, configuration and step when loading."""
    return {}


def training_contracts():
    r = MLB.training_contracts()
    r['event_label_sha256'] = {sp: hashlib.sha256((F / f'datasets/event/{sp}/clips.jsonl').read_bytes()).hexdigest()
                               for sp in ('train', 'mirror_train', 'val', 'test')}
    r['condition_policy_sha256'] = hashlib.sha256((HERE / 'config.json').read_bytes()).hexdigest()
    return r


def audit_full_train(dataset, sampler=None):
    r = MLB.audit_full_train(dataset, sampler)
    r['event_annotation_coverage'] = dict(dataset.coverage)
    r['condition_origin'] = 'Oracle/GT-derived Condition'
    return r


def describe(unit, cache=None):
    cache = cache or text_cache()
    tr = EventFrameDataset(unit, 'train', cache); va = EventFrameDataset(unit, 'val', cache)
    return {'unit': unit, 'architecture': 'MotionLab + E1 input Event fusion (framewise)', 'n_train': len(tr), 'n_val': len(va),
            'backbone': settings()['backbone'], 'fusion': fusion_settings(), 'train_coverage': dict(tr.coverage),
            'val_coverage': dict(va.coverage), 'component_sha256': component_fingerprint()}
