"""4-layer Transformer + 3-component 2-D logit Gaussian mixture; autoregressive in text order.

Token layout [CAP, C_0..C_{E-1}, W_0..W_{E-1}, Q_0..Q_{E-1}]:
  C_i holds only the event content (no window); W_j = content + known window (or the "unknown" embedding); Q_i reads out the distribution of event i.
  Visibility: CAP/C -> {CAP, C}; W_j -> {CAP, C, W_k<=j}; Q_i -> {CAP, C, W_j<i, Q_i}.
  Hence the output of Q_i depends only on the caption, all event contents and the windows of the events before i (checked value by value with perturbations).
Output variables: u = s/T, v = (e-s)/(T-s), each as a logit.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

LOG2PI = math.log(2 * math.pi)
FREQS = (1.0, 2.0, 4.0, 8.0)


def to_uv(win, T):
    """Frame window (...,2) int -> (x, y) logits; T broadcastable."""
    win = win.double(); T = T.double()
    s, e = win[..., 0], win[..., 1]
    u = (s / T).clamp(0.5 / T, 1 - 0.5 / T)
    rem = T - s
    v = ((e - s) / rem).clamp(0.5 / rem, 1 - 0.5 / rem)
    return torch.stack([torch.logit(u), torch.logit(v)], -1).float()


def from_uv(xy, T):
    """(x, y) logits -> half-open frame window [s, e), 0 <= s < e <= T."""
    T = T.double()
    u, v = torch.sigmoid(xy[..., 0].double()), torch.sigmoid(xy[..., 1].double())
    s = torch.floor(u * T + 1e-3).clamp(min=0)   # 1e-3-frame tolerance absorbs the float32 logit round-trip error
    s = torch.minimum(s, T - 1)
    rem = T - s
    d = torch.floor(v * rem + 0.5 + 1e-3).clamp(min=1)
    d = torch.minimum(d, rem)
    return torch.stack([s, s + d], -1).long()


def win_features(win, T):
    f = torch.stack([win[..., 0] / T, win[..., 1] / T], -1).float()
    feats = [f, (f[..., 1:] - f[..., :1])]
    for w in FREQS:
        feats += [torch.sin(math.pi * w * f), torch.cos(math.pi * w * f)]
    return torch.cat(feats, -1)                      # 2 + 1 + 16 = 19


def struct_mask(E, device):
    L = 1 + 3 * E
    allowed = torch.zeros(L, L, dtype=torch.bool, device=device)
    C = slice(1, 1 + E)
    allowed[0, 0] = True; allowed[0, C] = True
    allowed[C, 0] = True; allowed[C, C] = True
    for j in range(E):
        w = 1 + E + j
        allowed[w, 0] = True; allowed[w, C] = True; allowed[w, 1 + E:w + 1] = True
        q = 1 + 2 * E + j
        allowed[q, 0] = True; allowed[q, C] = True; allowed[q, 1 + E:1 + E + j] = True; allowed[q, q] = True
    return ~allowed                                   # True = masked


class SpanPlanner(nn.Module):
    def __init__(self, n_heads_vocab, d=256, layers=4, nhead=4, ffn=512, dropout=0.1, K=3, n_rel=7, n_level=5, max_order=32):
        super().__init__()
        self.K, self.max_order = K, max_order
        self.cap_in = nn.Linear(768, d); self.len_in = nn.Linear(3, d)
        self.ev_in = nn.Linear(768, d); self.parts_in = nn.Linear(5, d)
        self.head_emb = nn.Embedding(n_heads_vocab, d); self.rel_emb = nn.Embedding(n_rel, d)
        self.level_emb = nn.Embedding(n_level, d); self.order_emb = nn.Embedding(max_order, d)
        self.type_emb = nn.Embedding(4, d)
        self.win_in = nn.Linear(19, d); self.unk = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, nhead, ffn, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, K * 6)
        nn.init.normal_(self.unk, std=0.02)

    def forward(self, b, win, known):
        """b: tensor dict from featurize; win (N,E,2) long; known (N,E) bool. Returns (pi_logit, mu, log_sigma, rho)."""
        N, E = b['valid'].shape
        if E > self.max_order:
            raise ValueError(f'{E} events exceed max_order {self.max_order}')
        T = b['T'].float()
        lenf = torch.stack([torch.log(T / 188.0), T / 300.0, b['n_ev'].float() / 8.0], -1)
        cap = self.cap_in(b['cap']) + self.len_in(lenf) + self.type_emb.weight[0]
        cat = b['cat']
        content = (self.ev_in(b['ev']) + self.parts_in(b['parts']) + self.head_emb(cat[..., 0]) + self.rel_emb(cat[..., 1])
                   + self.level_emb(cat[..., 2]) + self.order_emb(cat[..., 3]))
        wf = self.win_in(win_features(win, T[:, None]))
        wtok = torch.where(known[..., None], wf, self.unk.expand_as(wf))
        x = torch.cat([cap[:, None], content + self.type_emb.weight[1], content + self.type_emb.weight[2] + wtok,
                       content + self.type_emb.weight[3]], 1)
        pad = ~b['valid']
        kpm = torch.cat([torch.zeros(N, 1, dtype=torch.bool, device=x.device), pad, pad, pad], 1)
        h = self.enc(x, mask=struct_mask(E, x.device), src_key_padding_mask=kpm)
        q = self.out(self.norm(h[:, 1 + 2 * E:])).view(N, E, self.K, 6)
        pi, mu = q[..., 0], q[..., 1:3]
        log_sigma = q[..., 3:5].clamp(-5.0, 3.0)
        rho = 0.95 * torch.tanh(q[..., 5])
        return pi, mu, log_sigma, rho


def mixture_logprob(params, xy):
    """xy (N,E,2) -> (N,E) log p."""
    pi, mu, ls, rho = params
    z = (xy[..., None, :] - mu) / ls.exp()
    one = 1 - rho ** 2
    q = (z[..., 0] ** 2 + z[..., 1] ** 2 - 2 * rho * z[..., 0] * z[..., 1]) / one
    comp = -LOG2PI - ls.sum(-1) - 0.5 * torch.log(one) - 0.5 * q
    return torch.logsumexp(Fn.log_softmax(pi, -1) + comp, -1)


def mixture_sample(params, noise, point=False):
    """noise (...,3): [uniform for the component choice, z1, z2]. point=True takes the mean of the largest-weight component (deterministic)."""
    pi, mu, ls, rho = params
    w = Fn.softmax(pi, -1)
    if point:
        k = w.argmax(-1)
    else:
        k = torch.searchsorted(w.cumsum(-1).contiguous(), noise[..., :1].contiguous()).clamp(max=w.shape[-1] - 1)[..., 0]
    g = lambda t: t.gather(-1, k[..., None])[..., 0]
    mx, my = g(mu[..., 0]), g(mu[..., 1])
    if point:
        return torch.stack([mx, my], -1)
    sx, sy, r = g(ls[..., 0].exp()), g(ls[..., 1].exp()), g(rho)
    z1, z2 = noise[..., 1], noise[..., 2]
    return torch.stack([mx + sx * z1, my + sy * (r * z1 + torch.sqrt(1 - r ** 2) * z2)], -1)
