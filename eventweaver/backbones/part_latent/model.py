"""Part-latent generator (the caption-only backbone of the paper, "B0": whole-sequence caption only).

Design:
* input: six-part VAE latents ``[B, T', 6, 32]``; flow matching with the upstream transport; pyramid sampling / CFG come from
  :class:`eventweaver.latent.flow_sampling.PartFlowSampling` (per-position noise level ``t: [B, T']``, block length 3).
* trunk: 8 blocks / d=256 / 8 heads; order within a block **Temporal -> Spatial -> Global Text Cross -> Motion FFN**;
  the timestep goes through AdaLN-Zero (9C: shift / scale / gate for the three branches T / S / F); temporal attention is
  non-causal (bidirectional).
* CFG unconditional branch: the whole text condition of a sample is zeroed, keeping its length mask (as the upstream ``DiT.mask_cond``).
* ``BConfig.use_events`` and ``BConfig.max_levels`` belong to an event-token branch that was explored during development and is
  not part of this release. They stay in the configuration only because the released checkpoints store the full configuration
  and loading compares it field by field; ``use_events`` must be ``False``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from eventweaver.latent.flow_sampling import PartFlowSampling                                 # noqa: E402
from eventweaver.latent.part_split import PART_ORDER                                           # noqa: E402
from eventweaver.latent.flow_weight import flow_losses_with_t                                  # noqa: E402
from eventweaver.latent.upstream_bridge import (LayerNorm, RMSNorm, SelfAttention, T2VCrossAttention,  # noqa: E402
                                       Sampler, TimestepEmbedder, create_transport, lengths_to_mask,
                                       rope_apply, rope_params)

ADALN_ORDER = ('T', 'S', 'F')
ROLES = ('shift', 'scale', 'gate')


@dataclass(frozen=True)
class BConfig:
    use_events: bool                      # must be False (kept so that stored checkpoint configurations match)
    latent_dim: int = 32
    num_parts: int = 6
    width: int = 256
    ff_size: int = 1024
    num_layers: int = 8
    num_heads: int = 8
    text_dim: int = 768
    cond_mask_prob: float = 0.1
    num_frame_per_block: int = 3
    max_latents: int = 97
    n_tokens: int = 96
    max_levels: int = 24                  # unused (kept so that stored checkpoint configurations match)
    sampling_timesteps: int = 50
    uncertainty_scale: float = 2.0
    scheduling_matrix_type: str = 'pyramid'
    chunk_size: int = 0
    num_past_latents: int = 1
    is_causal: bool = False               # fixed: temporal attention is bidirectional

    def __post_init__(self):
        if self.use_events:
            raise ValueError('use_events=True (event-token branch) is not part of this release')
        if self.is_causal:
            raise ValueError('temporal attention must be bidirectional (is_causal=False)')
        if self.width % self.num_heads:
            raise ValueError('width must be divisible by num_heads')


class PartTemporal(nn.Module):
    """Per-part temporal self-attention on ``[BP, T, C]``: bidirectional, temporal RoPE on q/k, explicit key mask."""

    def __init__(self, dim, num_heads, eps=1e-6):
        super().__init__()
        self.n, self.d = num_heads, dim // num_heads
        self.q_m, self.k_m, self.v_m, self.o_m = (nn.Linear(dim, dim) for _ in range(4))
        self.nq_m, self.nk_m = RMSNorm(dim, eps), RMSNorm(dim, eps)

    def forward(self, hm, km_valid, freqs):
        """hm: [BP,T,C]; km_valid: [BP,T] bool (True = valid key)."""
        bp, t, c = hm.shape
        q = rope_apply(self.nq_m(self.q_m(hm)).view(bp, t, self.n, self.d), freqs)
        k = rope_apply(self.nk_m(self.k_m(hm)).view(bp, t, self.n, self.d), freqs)
        v = self.v_m(hm).view(bp, t, self.n, self.d)
        # same precision rule as the upstream attention(): computed in fp32; bool mask True = visible
        out = Fn.scaled_dot_product_attention(q.transpose(1, 2).float(), k.transpose(1, 2).float(),
                                              v.transpose(1, 2).float(), attn_mask=km_valid[:, None, None, :])
        return self.o_m(out.transpose(1, 2).to(hm.dtype).flatten(2))


class BBlock(nn.Module):
    """One layer on ``[B, T', P, C]``: Temporal -> Spatial -> Text Cross -> Motion FFN."""

    def __init__(self, dim, ffn_dim, num_heads, num_parts, eps=1e-6):
        super().__init__()
        self.p = num_parts
        self.norm_t = LayerNorm(dim, eps)
        self.temporal = PartTemporal(dim, num_heads, eps)
        self.norm_s = LayerNorm(dim, eps)
        self.spatial = SelfAttention(dim, num_heads, True, eps)
        self.norm_c = LayerNorm(dim, eps, elementwise_affine=True)
        self.cross = T2VCrossAttention(dim, num_heads, True, eps)
        self.norm_f = LayerNorm(dim, eps)
        self.ffn1 = nn.Linear(dim, ffn_dim)
        self.ffn2 = nn.Linear(ffn_dim, dim)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, len(ADALN_ORDER) * len(ROLES) * dim))

    def zero_init_adaln(self):
        nn.init.zeros_(self.adaLN[-1].weight); nn.init.zeros_(self.adaLN[-1].bias)

    @staticmethod
    def _m(ch, branch, role):
        return ch[ADALN_ORDER.index(branch) * 3 + ROLES.index(role)].unsqueeze(2)          # [B,T',1,C]

    def forward(self, x, e, seq_lens, freqs, context, context_lens, valid):
        """x [B,T',P,C]; e [B,T',C]; valid [B,T'] bool."""
        b, t, p, c = x.shape
        ch = self.adaLN(e).chunk(9, dim=-1)
        # 1) Temporal: part is the inner index => flat index b*P + p
        h = self.norm_t(x) * (1 + self._m(ch, 'T', 'scale')) + self._m(ch, 'T', 'shift')
        om = self.temporal(h.permute(0, 2, 1, 3).reshape(b * p, t, c), valid.repeat_interleave(p, dim=0), freqs)
        x = x + om.view(b, p, t, c).permute(0, 2, 1, 3) * self._m(ch, 'T', 'gate')
        # 2) Spatial: the 6 parts of each frame, non-causal, no RoPE
        h = self.norm_s(x) * (1 + self._m(ch, 'S', 'scale')) + self._m(ch, 'S', 'shift')
        x = x + self.spatial(h.reshape(b * t, p, c), None).view(b, t, p, c) * self._m(ch, 'S', 'gate')
        # 3) Global Text Cross (as upstream: without AdaLN)
        x = x + self.cross(self.norm_c(x).reshape(b, t * p, c), context, context_lens).view(b, t, p, c)
        # 4) Motion FFN
        h = self.norm_f(x) * (1 + self._m(ch, 'F', 'scale')) + self._m(ch, 'F', 'shift')
        x = x + self.ffn2(Fn.gelu(self.ffn1(h), approximate='tanh')) * self._m(ch, 'F', 'gate')
        return torch.where(valid[:, :, None, None], x, torch.zeros((), dtype=x.dtype, device=x.device))


class BModel(PartFlowSampling):
    """Part-latent generator; sampling (generate / sample / forward_with_CFG) is inherited from PartFlowSampling."""

    def __init__(self, cfg: BConfig):
        nn.Module.__init__(self)
        self.cfg = cfg
        c, p, d = cfg.width, cfg.num_parts, cfg.latent_dim
        for k in ('sampling_timesteps', 'uncertainty_scale', 'scheduling_matrix_type', 'num_frame_per_block',
                  'n_tokens', 'chunk_size', 'num_past_latents', 'is_causal', 'cond_mask_prob'):
            setattr(self, k, getattr(cfg, k))
        self.t_embedder = TimestepEmbedder(c)
        self.x_in = nn.ModuleList([nn.Linear(d, c) for _ in range(p)])
        self.x_out = nn.ModuleList([nn.Linear(c, d) for _ in range(p)])
        self.part_embed = nn.Parameter(torch.zeros(p, c))
        self.y_embedder = nn.Linear(cfg.text_dim, c)
        self.blocks = nn.ModuleList([BBlock(c, cfg.ff_size, cfg.num_heads, p) for _ in range(cfg.num_layers)])
        self.register_buffer('freqs', rope_params(cfg.max_latents, c // cfg.num_heads), persistent=False)
        self.transport = create_transport(num_frame_per_block=cfg.num_frame_per_block)
        self.gen_diffusion = Sampler(self.transport)
        self.initialize_weights()

    def initialize_weights(self):
        def basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(basic)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.part_embed, std=0.02)
        for blk in self.blocks:
            blk.zero_init_adaln()
        for head in self.x_out:
            nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)

    def forward_step(self, x, t, conds, conds_mask, attention_mask, force_mask=False):
        b, tp, p, d = x.shape
        if tp > self.cfg.max_latents:
            raise ValueError(f"T'={tp} exceeds the RoPE table length {self.cfg.max_latents}")
        # CFG unconditional branch (training: cond_mask_prob, generation: force_mask)
        if force_mask:
            drop = torch.ones(b, dtype=torch.bool, device=x.device)
        elif self.training and self.cfg.cond_mask_prob > 0:
            drop = torch.bernoulli(torch.full((b,), self.cfg.cond_mask_prob, device=x.device)).bool()
        else:
            drop = torch.zeros(b, dtype=torch.bool, device=x.device)
        conds = torch.where(drop[:, None, None], torch.zeros((), dtype=conds.dtype, device=conds.device), conds)
        e = self.t_embedder(t, dtype=x.dtype)
        context = self.y_embedder(conds)
        seq_lens = attention_mask.sum(1)
        h = torch.stack([self.x_in[i](x[:, :, i]) for i in range(p)], 2) + self.part_embed.view(1, 1, p, -1)
        valid = attention_mask.bool()
        for blk in self.blocks:
            h = blk(h, e, seq_lens, self.freqs, context, conds_mask.sum(1), valid)
        return torch.stack([self.x_out[i](h[:, :, i]) for i in range(p)], 2)

    # ------------------------------------------------------------------ training objective
    def forward(self, latents, conds, conds_mask, m_lens):
        return self.forward_loss(latents, conds, conds_mask, m_lens)

    def forward_loss(self, latents, conds, conds_mask, m_lens):
        """Flow loss over the valid latent positions of the whole sequence. Returns (loss, diag, per_pos [B,T'])."""
        b, tp, p, d = latents.shape
        self._check_latent_len(tp)
        non_pad = lengths_to_mask(m_lens.to(latents.device), tp)
        latents = torch.where(non_pad[:, :, None, None], latents, torch.zeros_like(latents))
        kw = dict(conds=conds, conds_mask=conds_mask, attention_mask=non_pad, force_mask=False)
        per_part, _ = flow_losses_with_t(self.transport, self.forward_step, latents.clone(), kw, dim=(3,))
        pm = per_part.mean(-1)                                                       # [B, T']
        zero = torch.zeros((), dtype=pm.dtype, device=pm.device)
        loss = torch.where(non_pad, pm, zero).sum() / non_pad.sum().clamp_min(1)
        diag = {name: float((torch.where(non_pad, per_part[:, :, i], zero).sum() / non_pad.sum().clamp_min(1)).detach())
                for i, name in enumerate(PART_ORDER)}
        return loss, diag, torch.where(non_pad, pm, zero)

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, conds, conds_mask, latent_lens, cond_scale=1.0, prefix_latents=None):
        """Pyramid sampling of PartFlowSampling; with CFG the conditional batch becomes [cond; uncond]."""
        if prefix_latents is not None:
            raise ValueError('the whole sequence is generated at once; no prefix continuation')
        return super().generate(conds, conds_mask, latent_lens, cond_scale)
