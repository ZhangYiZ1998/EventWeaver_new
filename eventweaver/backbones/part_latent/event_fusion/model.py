"""B0 blocks/transport/sampler unchanged; fuse local conditions once at input."""
from __future__ import annotations

from contextlib import contextmanager
import torch
from torch import nn

from eventweaver.backbones.part_latent import baseline as base

_b0 = base.model_class()
BConfig = _b0.BConfig


class EventFusionModel(_b0.BModel):
    def __init__(self, cfg: BConfig, event_dim: int = 768, fusion_hidden: int | None = None):
        if cfg.num_parts != 6 or cfg.chunk_size:
            raise ValueError('+EventWeaver uses the six-part caption-only model without chunked generation')
        super().__init__(cfg)
        self.event_dim = event_dim
        hidden = fusion_hidden or cfg.width
        self.input_fusion = nn.Sequential(nn.Linear(cfg.width + event_dim, hidden),
                                          nn.GELU(), nn.Linear(hidden, cfg.width))
        for module in self.input_fusion:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        self._aligned_ctx = None

    @contextmanager
    def _conditions(self, features, mask):
        if self._aligned_ctx is not None:
            raise RuntimeError('Nested condition context: use independent model instances')
        self._aligned_ctx = (features, mask)
        try:
            yield
        finally:
            self._aligned_ctx = None

    def forward_step(self, x, t, conds, conds_mask, attention_mask, force_mask=False,
                     event_condition=None, event_mask=None):
        if event_condition is None:
            if self._aligned_ctx is None:
                raise ValueError('Provide an explicit schedule, including zeros for no events')
            event_condition, event_mask = self._aligned_ctx
        b, tp, p, _ = x.shape
        if (event_condition.ndim != 4 or event_condition.shape[0] != b
                or event_condition.shape[1] < tp or event_condition.shape[2:] != (p, self.event_dim)
                or event_mask is None or event_mask.shape != event_condition.shape[:3]
                or event_mask.dtype != torch.bool or event_condition.device != x.device
                or event_mask.device != x.device):
            raise ValueError('Aligned conditions/mask must match batch/time/part/device')
        if tp > self.cfg.max_latents:
            raise ValueError('Motion exceeds the frozen RoPE length')
        # Exactly the same sample-level CFG draw as B0. Drop BOTH modalities;
        # generation supplies zero Event features/masks for its unconditional half.
        if force_mask:
            drop = torch.ones(b, dtype=torch.bool, device=x.device)
        elif self.training and self.cfg.cond_mask_prob > 0:
            drop = torch.bernoulli(torch.full((b,), self.cfg.cond_mask_prob, device=x.device)).bool()
        else:
            drop = torch.zeros(b, dtype=torch.bool, device=x.device)
        conds = torch.where(drop[:, None, None], torch.zeros_like(conds), conds)
        valid = attention_mask.bool()
        keep = event_mask[:, :tp] & valid[..., None] & ~drop[:, None, None]
        local = torch.where(keep[..., None], event_condition[:, :tp], torch.zeros_like(event_condition[:, :tp]))
        if not torch.isfinite(local).all():
            raise ValueError('Nonfinite Event conditions at valid conditioned positions')
        e = self.t_embedder(t, dtype=x.dtype)
        context = self.y_embedder(conds)
        h = torch.stack([self.x_in[i](x[:, :, i]) for i in range(p)], 2)
        h = h + self.part_embed.view(1, 1, p, -1)
        h = self.input_fusion(torch.cat((h, local.to(h.dtype)), -1))
        h = torch.where(valid[..., None, None], h, torch.zeros_like(h))
        for block in self.blocks:
            h = block(h, e, valid.sum(1), self.freqs, context, conds_mask.sum(1), valid)
        return torch.stack([self.x_out[i](h[:, :, i]) for i in range(p)], 2)

    def forward(self, latents, conds, conds_mask, m_lens, event_condition, event_mask):
        return self.forward_loss(latents, conds, conds_mask, m_lens, event_condition, event_mask)

    def forward_loss(self, latents, conds, conds_mask, m_lens, event_condition, event_mask):
        with self._conditions(event_condition, event_mask):
            return super().forward_loss(latents, conds, conds_mask, m_lens)

    @torch.no_grad()
    def generate(self, conds, conds_mask, latent_lens, cond_scale=1.0, *, event_condition,
                 event_mask, prefix_latents=None):
        if prefix_latents is not None:
            raise ValueError('the whole sequence is generated at once; no prefix continuation')
        if event_condition.shape[0] != conds.shape[0]:
            raise ValueError('Schedule batch does not match Caption batch')
        if cond_scale != 1.0:
            event_condition = torch.cat((event_condition, torch.zeros_like(event_condition)), 0)
            event_mask = torch.cat((event_mask, torch.zeros_like(event_mask)), 0)
        with self._conditions(event_condition, event_mask):
            return super().generate(conds, conds_mask, latent_lens, cond_scale)
