#!/usr/bin/env python3
"""Training + validation model selection + gate + test time plans of the event span planner (4-layer Transformer).

usage (CPU):
  python -m eventweaver.planner.train --out-dir <new directory> [--epochs 100 --patience 10 --batch 128 --lr 3e-4] [--smoke N]
outputs: best.pt, log.jsonl, result.json (val/test metrics, two controls, gate),
      plans/test_seed{0..19}.jsonl (written even when the gate fails, but then not used for generation) + plans/test_point.jsonl + plans/MANIFEST.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from eventweaver.planner import data as D                    # noqa: E402
from eventweaver.planner.model import (SpanPlanner, to_uv, from_uv, mixture_logprob,  # noqa: E402
                                                 mixture_sample)

MAXE = 32          # event slots of pre-drawn noise per row (independent of batch composition)
N_SEEDS = 20
CAL_SAMPLES = 200
MIN_HEAD_COUNT = 20


def utc():
    return datetime.now(timezone.utc).isoformat()


def row_seed(seed, sample_id):
    return int(hashlib.sha256(f'event_span_planner|{seed}|{sample_id}'.encode()).hexdigest()[:15], 16)


def row_noise(seed, ids):
    out = np.zeros((len(ids), MAXE, 3), np.float32)
    for i, s in enumerate(ids):
        g = torch.Generator().manual_seed(row_seed(seed, s))
        out[i, :, 0] = torch.rand(MAXE, generator=g).numpy()
        out[i, :, 1:] = torch.randn(MAXE, 2, generator=g).numpy()
    return out


def batch(feat, idx, extra=None):
    """Take rows idx and trim the event dimension to their maximum number of events."""
    E = max(int(feat['n_ev'][idx].max()), 1)
    b = dict(cap=torch.from_numpy(feat['cap'][idx]),
             ev=torch.from_numpy(feat['table'][feat['ev_idx'][idx, :E]]),
             cat=torch.from_numpy(feat['cat'][idx, :E]), parts=torch.from_numpy(feat['parts'][idx, :E]),
             valid=torch.from_numpy(feat['valid'][idx, :E]), T=torch.from_numpy(feat['T'][idx]),
             n_ev=torch.from_numpy(feat['n_ev'][idx]))
    for k, v in (extra or {}).items():
        b[k] = torch.from_numpy(v[idx, :E])
    return b


@torch.no_grad()
def plan(model, b, noise, point=False):
    """Autoregressive sampling in text order; reads only b's input features and noise. Step i runs forward only for rows that have an event i (rows are independent; result unchanged)."""
    N, E = b['valid'].shape
    win = torch.zeros(N, E, 2, dtype=torch.long)
    known = torch.zeros(N, E, dtype=torch.bool)
    for i in range(E):
        act = torch.nonzero(b['valid'][:, i]).flatten()
        if len(act) == 0:
            continue
        sub = {k: v[act] for k, v in b.items()}
        params = model(sub, win[act], known[act])
        p_i = tuple(t[:, i] for t in params)
        xy = mixture_sample(p_i, noise[act, i], point=point)
        win[act, i] = from_uv(xy, sub['T'])
        known[act, i] = True
    return win


class StatsControl:
    """Control: one 2-D logit Gaussian per head fitted on the supervised training events (global fit for < 20 samples); events independent."""

    def __init__(self, feat, win, sup, vocab):
        xy = to_uv(torch.from_numpy(win), torch.from_numpy(feat['T'])[:, None])[torch.from_numpy(sup)].double()
        heads = torch.from_numpy(feat['cat'][..., 0])[torch.from_numpy(sup)]
        def fit(x):
            m = x.mean(0); c = torch.cov(x.T) + 1e-4 * torch.eye(2, dtype=x.dtype)
            sd = c.diagonal().sqrt(); r = (c[0, 1] / (sd[0] * sd[1])).clamp(-0.95, 0.95)
            return torch.cat([m, sd.log(), r[None]]).float()
        glob = fit(xy)
        P = glob.repeat(len(vocab), 1)
        self.n_fallback = 0
        for h in range(len(vocab)):
            m = heads == h
            if int(m.sum()) >= MIN_HEAD_COUNT:
                P[h] = fit(xy[m])
            else:
                self.n_fallback += 1
        self.P = P

    def params(self, b):
        p = self.P[b['cat'][..., 0]]                                    # (N,E,5)
        return (torch.zeros(*p.shape[:2], 1), p[..., None, 0:2], p[..., None, 2:4], p[..., None, 4])

    def plan(self, b, noise, point=False):
        w = from_uv(mixture_sample(self.params(b), noise, point=point), b['T'][:, None])
        return torch.where(b['valid'][..., None], w, 0)


def tiou(a, b):
    inter = (torch.minimum(a[..., 1], b[..., 1]) - torch.maximum(a[..., 0], b[..., 0])).clamp(min=0)
    union = torch.maximum(a[..., 1], b[..., 1]) - torch.minimum(a[..., 0], b[..., 0])
    return inter.double() / union.double()


def iterate(n, bs, n_ev=None):
    order = np.arange(n) if n_ev is None else np.argsort(n_ev, kind='stable')   # group by number of events, less padding
    for a in range(0, n, bs):
        yield np.sort(order[a:a + bs]) if n_ev is None else order[a:a + bs]


def to_dev(b, dev):
    return {k: v.to(dev) for k, v in b.items()}


@torch.no_grad()
def val_nll(model, feat, tg, bs=512, dev='cpu'):
    model.eval(); tot, cnt = 0.0, 0
    for idx in iterate(len(feat['T']), bs):
        b = to_dev(batch(feat, idx, tg), dev)
        lp = mixture_logprob(model(b, b['win'], b['sup']), to_uv(b['win'], b['T'][:, None]))
        tot += float(-lp[b['sup']].sum()); cnt += int(b['sup'].sum())
    return tot / cnt


@torch.no_grad()
def evaluate(model, ctrl, feat, tg, ids, bs=512):
    """val/test diagnostics: NLL, calibration (teacher-forced conditional distribution), tIoU / MAE / diversity of autoregressive sampling over 20 seeds, deterministic point plan."""
    model.eval()
    out = {}
    for name, planner in (('model', model), ('stats_control', ctrl)):
        nll_sum, cnt = 0.0, 0
        cover = {k: 0 for k in ('s50', 's90', 'e50', 'e90')}
        g = torch.Generator().manual_seed(12345)
        sampled = []                                   # per seed: list of (tiou, |ds|, |de|)
        point = []
        s_frames = []
        for idx in iterate(len(feat['T']), bs, feat['n_ev']):
            b = batch(feat, idx, tg)
            sup, gt, T = b['sup'], b['win'], b['T']
            params = planner(b, gt, sup) if name == 'model' else planner.params(b)
            nll_sum += float(-mixture_logprob(params, to_uv(gt, T[:, None]))[sup].sum()); cnt += int(sup.sum())
            # calibration: CAL_SAMPLES draws from the conditional distribution
            N, E = sup.shape
            nz = torch.cat([torch.rand(CAL_SAMPLES, N, E, 1, generator=g), torch.randn(CAL_SAMPLES, N, E, 2, generator=g)], -1)
            ps = tuple(t.expand(CAL_SAMPLES, *t.shape) for t in params)
            ws = from_uv(mixture_sample(ps, nz), T[None, :, None].expand(CAL_SAMPLES, N, 1))   # (S,N,E,2)
            for k, col in (('s', 0), ('e', 1)):
                x = ws[..., col].double()
                for lvl, (lo, hi) in (('50', (0.25, 0.75)), ('90', (0.05, 0.95))):
                    ql, qh = torch.quantile(x, lo, dim=0), torch.quantile(x, hi, dim=0)
                    inside = (gt[..., col] >= ql) & (gt[..., col] <= qh)
                    cover[k + lvl] += int(inside[sup].sum())
            # autoregressive sampling
            per_seed = []
            for sd in range(N_SEEDS):
                nz = torch.from_numpy(row_noise(sd, [ids[i] for i in idx])[:, :E])
                w = planner.plan(b, nz) if name == 'stats_control' else plan(planner, b, nz)
                per_seed.append(w)
            W = torch.stack(per_seed)                                       # (S,N,E,2)
            ti = tiou(W, gt.expand_as(W))
            sampled.append(torch.stack([ti, (W[..., 0] - gt[..., 0]).abs().double(), (W[..., 1] - gt[..., 1]).abs().double()], -1)[:, sup])
            s_frames.append(W.double().std(0)[sup])                         # (n_sup,2) standard deviation across seeds
            wp = planner.plan(b, torch.zeros(N, E, 3), point=True) if name == 'stats_control' else plan(planner, b, torch.zeros(N, E, 3), point=True)
            point.append(torch.stack([tiou(wp, gt), (wp[..., 0] - gt[..., 0]).abs().double(), (wp[..., 1] - gt[..., 1]).abs().double()], -1)[sup])
        S = torch.cat(sampled, 1); Pn = torch.cat(point, 0); Sd = torch.cat(s_frames, 0)
        out[name] = dict(nll=nll_sum / cnt, n_supervised=cnt,
                         coverage={k: v / cnt for k, v in cover.items()},
                         sampled=dict(tiou=float(S[..., 0].mean()), tiou_ge_0_5=float((S[..., 0] >= 0.5).double().mean()),
                                      mae_start=float(S[..., 1].mean()), mae_end=float(S[..., 2].mean()),
                                      tiou_per_seed=[float(S[k, :, 0].mean()) for k in range(N_SEEDS)]),
                         point=dict(tiou=float(Pn[:, 0].mean()), tiou_ge_0_5=float((Pn[:, 0] >= 0.5).double().mean()),
                                    mae_start=float(Pn[:, 1].mean()), mae_end=float(Pn[:, 2].mean())),
                         diversity=dict(std_start_frames=float(Sd[:, 0].mean()), std_end_frames=float(Sd[:, 1].mean())))
    whole = []
    for idx in iterate(len(feat['T']), bs):
        b = batch(feat, idx, tg)
        w = torch.stack([torch.zeros_like(b['win'][..., 0]), b['T'][:, None].expand_as(b['win'][..., 0])], -1)
        whole.append(torch.stack([tiou(w, b['win']), (w[..., 0] - b['win'][..., 0]).abs().double(),
                                  (w[..., 1] - b['win'][..., 1]).abs().double()], -1)[b['sup']])
    Wh = torch.cat(whole)
    out['whole_window_control'] = dict(tiou=float(Wh[:, 0].mean()), tiou_ge_0_5=float((Wh[:, 0] >= 0.5).double().mean()),
                                       mae_start=float(Wh[:, 1].mean()), mae_end=float(Wh[:, 2].mean()))
    return out


def gate(v):
    m, s, w = v['model'], v['stats_control'], v['whole_window_control']
    checks = {
        'nll_below_stats': m['nll'] < s['nll'],
        'sampled_tiou_above_stats': m['sampled']['tiou'] > s['sampled']['tiou'],
        'sampled_tiou_above_whole': m['sampled']['tiou'] > w['tiou'],
        'point_tiou_above_stats': m['point']['tiou'] > s['point']['tiou'],
        'point_tiou_above_whole': m['point']['tiou'] > w['tiou'],
        'diversity_nonzero': m['diversity']['std_start_frames'] > 1.0 and m['diversity']['std_end_frames'] > 1.0,
    }
    calib = {k: abs(m['coverage'][k] - float(k[1:]) / 100) for k in m['coverage']}
    return dict(checks=checks, passed=all(checks.values()), calibration_abs_dev=calib,
                calibration_flag=[k for k, d in calib.items() if d > 0.1])


def emit_plans(model, test_rows, vocab, tv, out, ident):
    rows = D.strip_targets(test_rows)                       # inference view: no target field
    feat = D.featurize(rows, vocab, tv)
    ids = [r['sample_id'] for r in rows]
    pdir = out / 'plans'; pdir.mkdir()
    files = {}
    for name, seed in [(f'test_seed{k}', k) for k in range(N_SEEDS)] + [('test_point', None)]:
        wins = [None] * len(rows)
        for idx in iterate(len(rows), 512, feat['n_ev']):
            b = batch(feat, idx)
            E = b['valid'].shape[1]
            nz = torch.zeros(len(idx), E, 3) if seed is None else torch.from_numpy(row_noise(seed, [ids[i] for i in idx])[:, :E])
            w = plan(model, b, nz, point=seed is None)
            for i, j in enumerate(idx):
                wins[j] = w[i, :len(rows[j]['events'])].tolist()
        p = pdir / f'{name}.jsonl'
        with open(p, 'w') as f:
            for r, w in zip(rows, wins):
                f.write(json.dumps(dict(sample_id=r['sample_id'], T=r['T'], plan_seed=seed, condition_origin='Caption-only planned',
                                        events=[dict(event_idx=e['event_idx'], head=e['head'], local_text=e['local_text'],
                                                     parts_hint=e['parts_hint'], start=int(a), end=int(z))
                                                for e, (a, z) in zip(r['events'], w)]), ensure_ascii=False) + '\n')
        files[p.name] = D.sha_file(p)
    (pdir / 'MANIFEST.json').write_text(json.dumps(dict(utc=utc(), files=files, **ident), ensure_ascii=False, indent=1))
    return files


def main(a):
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', os.environ.get('PLANNER_THREADS', '8'))))
    torch.manual_seed(0); rng = np.random.default_rng(0)
    out = a.out_dir.resolve()
    if a.checkpoint is not None and a.phase != 'eval':
        raise ValueError('--checkpoint is only used with --phase eval')
    if a.phase in ('all', 'train'):
        if out.exists():
            raise ValueError(f'output directory exists: {out}')
        out.mkdir(parents=True)
    elif a.checkpoint is not None:                 # released weights: no training directory
        out.mkdir(parents=True)
    elif not (out / 'train_done.json').exists():
        raise ValueError(f'the eval phase needs a directory with finished training: {out}')
    log = open(out / 'log.jsonl', 'a')
    say = lambda **k: (log.write(json.dumps(dict(utc=utc(), **k), ensure_ascii=False) + '\n'), log.flush(), print(json.dumps(k, ensure_ascii=False), flush=True))
    t0 = time.time()
    vocab = D.head_vocab(); parser = D.parser_records(); tv = D.TextVectors()
    rows, info, feat, tg = {}, {}, {}, {}
    for sp in ('train', 'val', 'test'):
        rows[sp], info[sp] = D.build_rows(sp, vocab, parser)
        if a.smoke:
            rows[sp] = rows[sp][:a.smoke]
        feat[sp] = D.featurize(rows[sp], vocab, tv)
        w, s = D.targets(rows[sp], feat[sp]['valid'].shape[1])
        tg[sp] = dict(win=w, sup=s)
    say(stage='data', info=info, vocab=len(vocab), sec=round(time.time() - t0, 1))
    ctrl = StatsControl(feat['train'], tg['train']['win'], tg['train']['sup'], vocab)
    model = SpanPlanner(len(vocab), layers=4)
    if a.phase in ('all', 'train'):
        train(a, model, feat, tg, out, say, t0, rng, vocab)
        if a.phase == 'train':
            return 0
    return finish(a, model, ctrl, rows, info, feat, tg, vocab, tv, out, say, t0)


def train(a, model, feat, tg, out, say, t0, rng, vocab):
    dev = torch.device(a.device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but not available')
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    n = len(feat['train']['T'])
    has_sup = np.flatnonzero(tg['train']['sup'].any(1))           # rows without supervised events do not enter training batches
    best, bad, step = float('inf'), 0, 0
    for ep in range(a.epochs):
        model.train(); perm = rng.permutation(has_sup); tl, tc = 0.0, 0
        for k in range(0, len(perm), a.batch):
            idx = np.sort(perm[k:k + a.batch])
            b = to_dev(batch(feat['train'], idx, tg['train']), dev)
            lr = a.lr * min(1.0, (step + 1) / a.warmup)
            for gp in opt.param_groups:
                gp['lr'] = lr
            lp = mixture_logprob(model(b, b['win'], b['sup']), to_uv(b['win'], b['T'][:, None]))
            loss = -lp[b['sup']].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss ep{ep} step{step}')
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1
            tl += float(loss) * int(b['sup'].sum()); tc += int(b['sup'].sum())
        v = val_nll(model, feat['val'], tg['val'], dev=dev)
        improved = v < best - 1e-4
        if improved:
            best, bad = v, 0
            torch.save(dict(model={k: t.detach().cpu() for k, t in model.state_dict().items()}, epoch=ep, step=step, val_nll=v, vocab=vocab,
                            config=dict(d=256, layers=4, nhead=4, ffn=512, K=3)), out / 'best.pt')
        else:
            bad += 1
        say(stage='epoch', epoch=ep, updates=step, train_nll=tl / tc, val_nll=v, best=best, improved=improved,
            last_grad_norm=float(gn), sec=round(time.time() - t0, 1))
        if bad >= a.patience:
            stop = 'early_stopping'
            break
        if a.time_budget_min and time.time() - t0 > a.time_budget_min * 60:
            stop = 'time_budget'
            break
    else:
        stop = 'max_epochs'
    model.cpu()
    (out / 'train_done.json').write_text(json.dumps(dict(utc=utc(), stop=stop, epochs_run=ep + 1, updates=step, best_val_nll=best,
                                                         device=str(dev), gpu=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
                                                         best_sha256=D.sha_file(out / 'best.pt')), ensure_ascii=False, indent=1))
    say(stage='train_done', stop=stop, epochs_run=ep + 1, updates=step, best_val_nll=best)


def finish(a, model, ctrl, rows, info, feat, tg, vocab, tv, out, say, t0):
    if a.checkpoint is not None:
        best, td = a.checkpoint.resolve(), None
    else:
        best = out / 'best.pt'
        td = json.loads((out / 'train_done.json').read_text())
        if D.sha_file(best) != td['best_sha256']:
            raise ValueError('best.pt does not match the end-of-training record')
    ck = torch.load(best, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'])
    res = dict(utc=utc(), schema='eventweaver.event_span_planner.v1', best_epoch=ck['epoch'], best_val_nll=ck['val_nll'], train_done=td,
               stats_control_fallback_heads=ctrl.n_fallback, data=info, smoke=a.smoke)
    for sp in ('val', 'test'):
        ids = [r['sample_id'] for r in rows[sp]]
        res[sp] = evaluate(model, ctrl, feat[sp], tg[sp], ids)
        say(stage='eval', split=sp, model=res[sp]['model'], stats=res[sp]['stats_control'], whole=res[sp]['whole_window_control'])
    res['gate_val'] = gate(res['val'])
    ident = dict(checkpoint=str(best), checkpoint_sha256=D.sha_file(best),
                 code_sha256={p.name: D.sha_file(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                 text_cache=tv.identity, parser_events_sha256=D.sha_file(D.PARSER_EVENTS),
                 test_index_sha256=D.sha_file(D.F / 'datasets/long_sequence/test/index.jsonl'), vocab_size=len(vocab))
    res['identity'] = ident
    if not a.smoke:   # plans are always written with the gate result; with a failed gate they are not used for generation
        res['plans'] = emit_plans(model, rows['test'], vocab, tv, out, ident)
    (out / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    say(stage='done', gate=res['gate_val'], sec=round(time.time() - t0, 1))
    return 0 if res['gate_val']['passed'] else 3


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--patience', type=int, default=10)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--smoke', type=int, default=0, help='use only the first N rows of each split (smoke run)')
    ap.add_argument('--device', default='cpu', help='training only; evaluation and plan output always run on CPU (the verified path)')
    ap.add_argument('--phase', choices=('all', 'train', 'eval'), default='all', help='run training and evaluation as separate jobs')
    ap.add_argument('--time-budget-min', type=float, default=0, help='wall-clock budget of the training phase (minutes, 0 = none); stops on time and keeps best')
    ap.add_argument('--checkpoint', type=Path, default=None,
                    help='with --phase eval: evaluate and emit test plans from this checkpoint (e.g. the released weights)')
    sys.exit(main(ap.parse_args()))
