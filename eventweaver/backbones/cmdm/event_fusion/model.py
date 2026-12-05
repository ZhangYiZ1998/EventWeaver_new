"""CMDM + EventWeaver: the original CMDM DiT (unchanged) + the input-side event fusion of EventWeaver, attached at ``x_embedder``.

Design:
- CMDM has a single whole-body token per latent step (6 parts x 32 concatenated to 192, see eventweaver/backbones/cmdm/model.py:pack),
  so the compiled per-part event features ``[B,S,6,768]`` are concatenated part-major, dimension-minor in the same part order into 4608 dimensions;
  parts without events are 0 for the whole span, with no extra marker.
- Event encoding is identical to EventWeaver (frozen DistilBERT token mean of local_text; compile_conditions onto the latent grid of 4 frames per cell).
- Fusion: ``h = MLP(cat(x_embedder(x), event_4608))``, MLP = Linear(512+4608->512) . GELU . Linear(512->512),
  xavier + zero bias, no residual, fused once before the first layer (as the input_fusion of eventweaver/backbones/part_latent/event_fusion/model.py).
- CFG: caption and events are dropped together in the same per-sample draw. The draw is still produced by the same
  ``torch.bernoulli`` of the original ``mask_cond`` (Causal_DiT.py:138-148); only its result is recorded for the fusion layer; ``mask_cond``
  is called before ``x_embedder`` (Causal_DiT.py:159-160).
- Generation: the original generate doubles the batch and zeros the caption in the second half (Causal_DiT.py:282-285); events are doubled and zeroed the same way.

No upstream / CMDM baseline / EventWeaver file is changed: after constructing the original DiT, ``x_embedder``, ``mask_cond`` and ``forward_step`` are replaced on the instance.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent


from eventweaver.backbones.cmdm import model as CM  # noqa: E402  caption-only CMDM component (read-only reuse)
PROJECT = CM.PROJECT
B0B = CM.B0B
setup = CM.setup
pack, unpack = CM.pack, CM.unpack
PART_ORDER = ('rot', 'spin', 'lhand', 'rhand', 'lleg', 'rleg')


def fusion_settings():
    return json.loads((HERE / 'config.json').read_text())


class EventInputFusion(nn.Module):
    """Replacement of the original ``x_embedder``: after the original Linear(192->512), concatenates the 4608-D part event features and returns to 512 with a two-layer MLP.

    Input ``x`` has the original shape ``[B,L,1,192]``, output ``[B,L,1,512]`` (the original then applies ``flatten(2)``).
    The host model places the event features in ``owner._event_step`` in every forward_step; this module only reads them.
    """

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
            raise RuntimeError('x_embedder called without event context / CFG draw')
        b, tp, j, _ = x.shape
        if j != 1:
            raise ValueError('CMDM input must be [B,L,1,192]')
        feat, mask, valid, drop = step['features'], step['mask'], step['valid'], step['drop']
        if feat.shape[0] != b or feat.shape[1] < tp or valid.shape != (b, tp) or drop.shape != (b,):
            raise ValueError('event context does not match the batch / time length of the input')
        keep = mask[:, :tp] & valid[..., None] & ~drop[:, None, None]              # [B,L,6]
        local = torch.where(keep[..., None], feat[:, :tp], torch.zeros_like(feat[:, :tp]))
        if not torch.isfinite(local).all():
            raise ValueError('non-finite event features at valid, kept positions')
        local = local.reshape(b, tp, 1, self.n_parts * self.event_dim)            # part-major, dimension-minor
        h = self.base(x)
        return self.input_fusion(torch.cat((h, local.to(h.dtype)), -1))


def _attach(model, cfg):
    """Attach the fusion layer to an original DiT instance; original methods are called through the class attributes, without copying source."""
    DiT = type(model)
    fusion = EventInputFusion(model.x_embedder, cfg['event_dim'], len(PART_ORDER), cfg['fusion_hidden'])
    model.x_embedder = fusion
    model._event_ctx = None

    def mask_cond(cond, force_mask=False):
        # same branch and same random call as the original Causal_DiT.py:138-148; additionally records whether each sample was dropped
        t, bs, d = cond.shape
        if force_mask:
            drop = torch.ones(bs, dtype=torch.bool, device=cond.device); out = torch.zeros_like(cond)
        elif model.training and model.cond_mask_prob > 0.0:
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * model.cond_mask_prob).view(1, bs, 1)
            drop = mask.view(bs).bool(); out = cond * (1.0 - mask)
        else:
            drop = torch.zeros(bs, dtype=torch.bool, device=cond.device); out = cond
        if fusion._step is None:
            raise RuntimeError('mask_cond called outside forward_step')
        fusion._step['drop'] = drop
        return out

    def forward_step(x, t, conds, conds_mask, attention_mask, force_mask=False):
        ctx = model._event_ctx
        if ctx is None:
            raise RuntimeError('no event context: training / generation must go through forward_loss_events / generate_events (pass all zeros when there are no events)')
        feat, mask = ctx
        b, tp = x.shape[:2]
        if (feat.ndim != 4 or feat.shape[0] != b or feat.shape[1] < tp or feat.shape[2:] != (len(PART_ORDER), cfg['event_dim'])
                or mask.shape != feat.shape[:3] or mask.dtype != torch.bool or feat.device != x.device or mask.device != x.device):
            raise ValueError(f'event condition shape / device mismatch: feat {tuple(feat.shape)} mask {tuple(mask.shape)} x {tuple(x.shape)}')
        fusion._step = dict(features=feat, mask=mask, valid=attention_mask.bool(), drop=None)
        try:
            return DiT.forward_step(model, x, t, conds, conds_mask, attention_mask, force_mask=force_mask)
        finally:
            fusion._step = None

    model.mask_cond = mask_cond
    model.forward_step = forward_step
    return model


def build_model(cache):
    """build_model of the CMDM baseline (same construction, same CachedText), then the fusion layer is attached."""
    model = CM.build_model(cache)
    return _attach(model, fusion_settings())


@contextmanager
def event_context(model, features, mask):
    if model._event_ctx is not None:
        raise RuntimeError('nested event context')
    model._event_ctx = (features, mask)
    try:
        yield
    finally:
        model._event_ctx = None


def forward_loss_events(model, latents, texts, m_lens, event_condition, event_mask):
    with event_context(model, event_condition, event_mask):
        return model.forward_loss(latents, texts, m_lens)


@torch.no_grad()
def generate_events(model, texts, m_lens, event_condition, event_mask, cond_scale=1.0):
    if event_condition.shape[0] != len(texts):
        raise ValueError('event batch does not match the caption batch')
    if cond_scale != 1.0:                                   # the original doubles the batch with an unconditional second half; events are zeroed in the second half
        event_condition = torch.cat((event_condition, torch.zeros_like(event_condition)), 0)
        event_mask = torch.cat((event_mask, torch.zeros_like(event_mask)), 0)
    with event_context(model, event_condition, event_mask):
        return model.generate(list(texts), m_lens, cond_scale=cond_scale)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
