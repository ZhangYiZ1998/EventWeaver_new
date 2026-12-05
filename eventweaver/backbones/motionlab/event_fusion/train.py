#!/usr/bin/env python3
"""MotionLab + EventWeaver training entry (FullSeq): a copy of eventweaver/backbones/motionlab/train.py with only the event-related parts changed.

Differences from the MotionLab baseline trainer (everything else is identical line by line):
1. imports: ml_event (this component; the MotionLab baseline component is loaded by path) instead of baseline;
2. model / data: MotionLabEventModel (input fusion at noisy_motion_embed), EventFrameDataset + a collate compiling events per frame;
3. batch_to also passes event_weights / event_vectors / event_mask (split along the batch axis with the micro-batches);
4. fullseq only; the component / data contract checks also cover the event compilation code and the event annotation files.
The training recipe is training_defaults of the MotionLab baseline configuration (the same file as the baseline). The baseline docstring follows:

Paired MotionLab training entry of EventWeaver.

Event and FullSeq both work directly on whole-body 141-D frames; no VAE, no temporal compression, no part grouping.
Training loop, EMA, fixed-noise validation, bucket RNG and schedule are those of the part-latent trainer.
--inspect loads no generator weights and does not train; a real run needs an explicit budget and output directory.
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from eventweaver.backbones.motionlab.baseline import load_contract
from eventweaver.backbones.motionlab.event_fusion.ml_event import (F,PROJECT,HERE,settings,build_model,text_cache,collate,
                      verify_component,component_fingerprint,describe,training_contracts,audit_full_train)
from eventweaver.backbones.motionlab.event_fusion.ml_event import EventFrameDataset as BaselineDataset
from eventweaver.latent.data import DiscreteBucketBatchSampler,LengthContract
from eventweaver.latent.feat_norm import load_feat141_norm
from eventweaver.latent.judging import fixed_noise


def param_groups(model, wd):
    decay, no = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim >= 2 else no).append(p)
    return [{'params': decay, 'weight_decay': wd}, {'params': no, 'weight_decay': 0.0}]


def lr_lambda(warmup, total):
    def f(s):
        if s < warmup:
            return (s + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup))))
    return f


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)

    def copy_to(self, model):
        sd = model.state_dict()
        for k, v in self.shadow.items():
            sd[k].copy_(v.to(sd[k].dtype))


def batch_to(batch, device, norm):
    motion=batch['feat'].to(device);lens=batch['valid_frames'].to(device)
    valid=torch.arange(motion.shape[1],device=device)[None,:]<lens[:,None]
    motion=torch.where(valid[...,None],norm(motion),torch.zeros_like(motion))
    return dict(motions=motion,conds=batch['cond'].to(device),conds_mask=batch['text_mask'].to(device),m_lens=lens,
                event_weights=batch['event_weights'].to(device),event_vectors=batch['event_vectors'].to(device),
                event_mask=batch['event_mask'].to(device))


def micro_batches(kw,size):
    n=kw['motions'].shape[0]
    for i in range(0,n,size):yield {k:v[i:i+size] for k,v in kw.items()}


def train_batch(model,kw,amp,micro_batch_size):
    """One effective batch; weight micro losses by their valid frame counts."""
    total=float(kw['m_lens'].sum());value=0.0
    for micro in micro_batches(kw,micro_batch_size):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):loss,_,_=model(**micro)
        if not torch.isfinite(loss):return float('nan')
        weight=float(micro['m_lens'].sum())/total
        (loss*weight).backward();value+=float(loss.detach())*weight
    return value


@torch.no_grad()
def evaluate(model, loader, args, device, norm, amp):
    model.eval(); tot = n = 0.0
    with fixed_noise(args.eval_fixed_noise_seed):
        for i, batch in enumerate(loader):
            if args.eval_batches > 0 and i >= args.eval_batches:
                break
            kw = batch_to(batch, device, norm)
            for micro in micro_batches(kw,args.micro_batch_size):
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):loss,_,_=model(**micro)
                w=float(micro['m_lens'].sum());tot+=float(loss)*w;n+=w
    model.train()
    return tot / n


def rng_state():
    return {'py': random.getstate(), 'np': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng(s):
    random.setstate(s['py']); np.random.set_state(s['np']); torch.set_rng_state(s['torch'])
    if s['cuda'] is not None:
        torch.cuda.set_rng_state_all(s['cuda'])


def atomic_save(payload, path):
    """A killed writer must not destroy the last resumable checkpoint."""
    tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,tmp)
    os.replace(tmp,path)


def main():
    defaults=settings()['training_defaults']
    ap = argparse.ArgumentParser()
    ap.add_argument('--unit', required=True, choices=['fullseq'])
    ap.add_argument('--inspect', action='store_true', help='only check configuration, data and cache coverage; no training')
    ap.add_argument('--out-dir', type=Path)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=defaults['batch_size'])
    ap.add_argument('--micro-batch-size',type=int,default=defaults['micro_batch_size'],help='Only split the batch axis; never split or downsample time')
    ap.add_argument('--lr', type=float, default=defaults['lr'])
    ap.add_argument('--weight-decay', type=float, default=defaults['weight_decay'])
    ap.add_argument('--betas', type=float, nargs=2, default=defaults['betas'])
    ap.add_argument('--warmup-frac', type=float, default=defaults['warmup_frac'])
    ap.add_argument('--max-steps', type=int, help='total steps of the cosine schedule (fixes the schedule; must be set in advance)')
    ap.add_argument('--grad-clip', type=float, default=defaults['grad_clip'])
    ap.add_argument('--ema-decay', type=float, default=defaults['ema_decay'])
    ap.add_argument('--eval-every', type=int, default=2000)
    ap.add_argument('--eval-batches', type=int, default=0, help='0 = the whole val split')
    ap.add_argument('--eval-fixed-noise-seed', type=int, default=defaults['eval_fixed_noise_seed'])
    ap.add_argument('--overfit-n', type=int, default=0, help='>0: train repeatedly on the first N items of the current unit and evaluate on the same items')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--stop-after-seconds', type=int, default=0)
    ap.add_argument('--ema-snapshots-from', type=int, default=0, help='>0: from this step on, save an extra EMA snapshot ema_step<N>.pt at every evaluation (selection candidates)')
    ap.add_argument('--stop-at-step', type=int, default=0, help='>0: save and exit at this step (for the resume-equivalence check)')
    ap.add_argument('--loader-global-rng', action='store_true',
                    help='positive control of the checks only: the training DataLoader gets no dedicated generator (its seed comes from the global RNG and the random stream shifts after a resume)')
    ap.add_argument('--resume', type=Path, default=None)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    verify_component()
    args.width=settings()['backbone']['width'];args.cond_mask_prob=settings()['backbone']['cond_mask_prob']
    if args.inspect:
        print(json.dumps(describe(args.unit), ensure_ascii=False, indent=2));return 0
    if not args.max_steps or args.max_steps<1 or args.out_dir is None:
        ap.error('training requires an explicit positive --max-steps and --out-dir; training is never started implicitly')
    if args.batch_size<1 or args.micro_batch_size<1 or args.eval_every<1 or args.workers<0:
        ap.error('batch/eval interval must be positive and workers nonnegative')
    args.out_dir=args.out_dir.resolve()
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and args.resume is None:
        ap.error('output directory is not empty; use a new directory or --resume')
    t0 = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    contract = load_contract()
    cache = text_cache()
    tr = BaselineDataset(args.unit,'train',cache,args.overfit_n)
    va = tr if args.overfit_n else BaselineDataset(args.unit,'val',cache)
    col = lambda b: collate(b, contract)
    samp = DiscreteBucketBatchSampler([r['length'] for r in tr.rows], contract, args.batch_size, shuffle=True, seed=args.seed)
    composition=({'diagnostic_overfit':args.overfit_n} if args.overfit_n else audit_full_train(tr,samp))
    vsamp = DiscreteBucketBatchSampler([r['length'] for r in va.rows], contract, args.batch_size, shuffle=False)
    vl = DataLoader(va, batch_sampler=vsamp, collate_fn=col, num_workers=args.workers)
    norm = load_feat141_norm(None, device=device)
    model = build_model().to(device)
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr, betas=tuple(args.betas))
    warm = max(1, round(args.warmup_frac * args.max_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(warm, args.max_steps))
    ema = EMA(model, args.ema_decay)
    step, epoch, batch_in_epoch, best, skips, updates = 0, 0, 0, float('inf'), 0, 0
    hist = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=False)
        if ck.get('component_sha256')!=component_fingerprint():raise SystemExit('resume: backbone / configuration / adapter code version differs')
        if ck.get('training_contracts')!=training_contracts():raise SystemExit('resume: data / normaliser / text cache identity differs')
        for k in ('unit', 'max_steps', 'batch_size', 'micro_batch_size', 'seed', 'overfit_n', 'width', 'lr', 'weight_decay', 'betas', 'warmup_frac', 'grad_clip', 'ema_decay', 'cond_mask_prob', 'eval_fixed_noise_seed', 'eval_every', 'eval_batches', 'loader_global_rng'):
            if ck['args'][k] != getattr(args, k):
                raise SystemExit(f'resume arguments differ from the checkpoint: {k} {ck["args"][k]} vs {getattr(args, k)}')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        ema.shadow = {k: v.to(device) for k, v in ck['ema'].items()}
        step, epoch, batch_in_epoch, best, skips, updates, hist = (ck[k] for k in ('step', 'epoch', 'batch_in_epoch', 'best', 'skips', 'updates', 'hist'))
        set_rng(ck['rng'])
        print(f'resumed from {args.resume}: step={step}', flush=True)
    meta = dict(args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, n_train=len(tr), n_val=len(va),
                params=sum(p.numel() for p in model.parameters()), trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                use_vae=False,temporal_downsample=1,motion_dim=141,amp_bf16=amp,warmup_steps=warm,
                generator_component_sha256=component_fingerprint(), training_contracts=training_contracts(),train_composition=composition,
                host=os.uname().nodename,slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                device_name=torch.cuda.get_device_name() if device.type=='cuda' else str(device))
    (args.out_dir / 'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False), flush=True)

    def save(path):
        atomic_save(dict(model=model.state_dict(), ema=ema.shadow, opt=opt.state_dict(), sched=sched.state_dict(), step=step, epoch=epoch,
                        batch_in_epoch=batch_in_epoch, best=best, skips=skips, updates=updates, hist=hist, rng=rng_state(),
                        args=meta['args'], cfg=model.cfg.__dict__, component_sha256=component_fingerprint(), training_contracts=training_contracts()), path)

    model.train(); run_loss = []; gnorms = []
    while step < args.max_steps:
        samp.set_epoch(epoch, start_batch=batch_in_epoch)
        # dedicated generator: building the DataLoader iterator takes _base_seed without consuming the global RNG (otherwise rebuilding the loader after a resume shifts the flow noise stream by one)
        lg = None if args.loader_global_rng else torch.Generator().manual_seed(args.seed * 100003 + epoch)
        loader = DataLoader(tr, batch_sampler=samp, collate_fn=col, num_workers=args.workers, generator=lg)
        for batch in loader:
            kw = batch_to(batch, device, norm)
            loss=train_batch(model,kw,amp,args.micro_batch_size)
            batch_in_epoch += 1
            if not math.isfinite(loss):
                skips += 1; opt.zero_grad(set_to_none=True)
            else:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
                if not math.isfinite(gn):
                    skips += 1; opt.zero_grad(set_to_none=True)
                else:
                    opt.step(); opt.zero_grad(set_to_none=True); ema.update(model); updates += 1
                    run_loss.append(float(loss)); gnorms.append(gn)
            sched.step(); step += 1
            if step in (1,50) or step%100==0:
                print(json.dumps(dict(kind='progress',step=step,epoch=epoch,updates=updates,skips=skips,
                                      skip_rate=skips/step,elapsed_s=round(time.time()-t0,1),
                                      lr=sched.get_last_lr()[0]),ensure_ascii=False),flush=True)
            if step >= 50 and skips / step > 0.05:
                raise SystemExit(f'skip rate {skips / step:.3f} > 0.05 (step {step}), aborting')
            if step % args.eval_every == 0 or step == args.max_steps:
                vr = evaluate(model, vl, args, device, norm, amp)
                raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
                ema.copy_to(model); ve = evaluate(model, vl, args, device, norm, amp); model.load_state_dict(raw)
                del raw
                if not math.isfinite(vr) or not math.isfinite(ve):
                    raise SystemExit(f'Nonfinite validation loss: raw={vr}, EMA={ve}')
                rec = dict(step=step, train_loss=float(np.mean(run_loss)) if run_loss else None, val_raw=vr, val_ema=ve,
                           lr=sched.get_last_lr()[0], grad_norm_p95=float(np.percentile(gnorms, 95)) if gnorms else None,
                           updates=updates, skip_rate=skips / step, ema_init_residual=args.ema_decay ** updates,
                           elapsed_s=round(time.time() - t0, 1),
                           peak_mem_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device.type == 'cuda' else None)
                hist.append(rec); run_loss, gnorms = [], []
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                if ve < best:
                    best = ve
                    atomic_save(dict(ema=ema.shadow, step=step, val_ema=ve, cfg=model.cfg.__dict__, component_sha256=component_fingerprint(), training_contracts=training_contracts(), args=meta['args']), args.out_dir / 'best_ema.pt')
                if args.ema_snapshots_from and step >= args.ema_snapshots_from:
                    atomic_save(dict(ema=ema.shadow, step=step, val_ema=ve, cfg=model.cfg.__dict__, component_sha256=component_fingerprint(), training_contracts=training_contracts(), args=meta['args']),
                               args.out_dir / f'ema_step{step:06d}.pt')
                save(args.out_dir / 'last.pt')
                (args.out_dir / 'history.json').write_text(json.dumps(hist, ensure_ascii=False, indent=1))
            if step >= args.max_steps:
                break
            if args.stop_at_step and step == args.stop_at_step:
                save(args.out_dir / 'last.pt'); print(f'reached --stop-at-step, saved and exiting at step={step}', flush=True); return 0
            if args.stop_after_seconds and time.time() - t0 > args.stop_after_seconds:
                save(args.out_dir / 'last.pt'); print(f'time budget reached, saved and exiting at step={step}', flush=True); return 0
        else:
            print(json.dumps(dict(kind='epoch_complete',epoch=epoch,step=step,updates=updates,
                                  skips=skips,skip_rate=skips/max(1,step)),ensure_ascii=False),flush=True)
            epoch += 1; batch_in_epoch = 0
            continue
    save(args.out_dir / 'last.pt')
    (args.out_dir / 'DONE').write_text(json.dumps(dict(step=step, best_val_ema=best), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
