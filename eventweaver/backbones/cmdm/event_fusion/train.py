#!/usr/bin/env python3
"""CMDM + EventWeaver training entry (FullSeq): a copy of eventweaver/backbones/cmdm/train.py with only the event-related parts changed.

Differences from the CMDM baseline trainer (everything else is identical line by line):
1. model: build_model of eventweaver/backbones/cmdm/event_fusion/model.py (original DiT + input fusion at x_embedder);
2. data: FusionDataset / collate of EventWeaver (the same FullSeq rows as the part-latent model + Oracle events compiled onto the latent grid);
3. loss: forward_loss_events receives event_condition / event_mask;
4. the component / data contract checks also cover the CMDM baseline component, the event compilation code and the event annotation files.
The training recipe is `training` of eventweaver/backbones/cmdm/config.json (the same file as the baseline). The baseline docstring follows:

Training entry of the CMDM caption-only baseline (FullSeq): the original CMDM DiT + the original training recipe; data / VAE / text cache as in the part-latent model.

The recipe is taken item by item from the original train/train_ae_dit.py (sources in training_source of config.json):
AdamW(model.parameters(), betas=(0.9,0.99), lr=2e-4, wd=1e-5); update_lr_warm_up for the first 2000 iterations; MultiStepLR([50000], 0.1) stepped every iteration;
update_ema(model, ema_model, 0.9999) every step; no gradient clipping; fp32. Warm-up / EMA call the functions of the original utils/train_utils.py directly.
All differences from the original are listed in deviations_from_upstream of config.json. Infrastructure (resume, RNG, fixed-noise val, atomic checkpoints, selection) follows the part-latent trainer.
A real run needs an explicit --max-steps and a new --out-dir; no job is submitted automatically.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from eventweaver import paths as _paths
from eventweaver.backbones.cmdm.event_fusion.model import HERE, PROJECT, CM, B0B, setup, build_model, pack, forward_loss_events, fusion_settings
settings, upstream_train_utils, verify_sources = CM.settings, CM.upstream_train_utils, CM.verify_sources
setup()
from eventweaver.backbones.part_latent.event_fusion.data import FusionDataset, collate as event_collate  # noqa: E402
from eventweaver.latent.data import DiscreteBucketBatchSampler, LengthContract  # noqa: E402
from eventweaver.latent.feat_norm import load_feat141_norm  # noqa: E402
from eventweaver.latent.judging import fixed_noise  # noqa: E402

RESUME_KEYS = ('max_steps', 'batch_size', 'seed', 'overfit_n', 'lr', 'betas', 'weight_decay', 'warm_up_iter', 'milestones', 'lr_decay',
               'ema_decay', 'latent_source', 'eval_fixed_noise_seed', 'eval_every', 'eval_batches', 'loader_global_rng')


def component_fingerprint():
    """sha256 over this component's source files (recorded in checkpoints written by this release)."""
    return _paths.source_fingerprint(HERE)


def verify_component():
    """Checkpoint identity is verified by file sha256 and training step when loading."""
    return {}


def training_contracts():
    r = B0B.training_contracts()
    r['event_label_sha256'] = {sp: hashlib.sha256((B0B.F / f'datasets/event/{sp}/clips.jsonl').read_bytes()).hexdigest()
                               for sp in ('train', 'mirror_train', 'val', 'test')}
    r['condition_policy_sha256'] = hashlib.sha256((HERE / 'config.json').read_bytes()).hexdigest()
    return r


def audit_full_train(dataset, sampler=None):
    r = B0B.audit_full_train(dataset, sampler)
    r['event_annotation_coverage'] = dict(dataset.coverage)
    r['condition_origin'] = 'Oracle/GT-derived Condition'
    return r


def event_kw(batch, device):
    a = batch['aligned_events']
    return a['event_condition'].to(device), a['event_mask'].to(device)


def rng_state():
    return {'py': random.getstate(), 'np': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng(s):
    random.setstate(s['py']); np.random.set_state(s['np']); torch.set_rng_state(s['torch'])
    if s['cuda'] is not None:
        torch.cuda.set_rng_state_all(s['cuda'])


def atomic_save(payload, path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def latents_of(batch, vae, args, epoch, device, norm):
    """The part-latent encoding path (posterior mean) -> concatenated to the original input shape [B,T',1,192]."""
    return pack(B0B.encode_latents(vae, batch, args, epoch, device, norm))


def grad_norm(model):
    g = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
    return float(torch.norm(torch.stack(g))) if g else 0.0


@torch.no_grad()
def evaluate(model, vae, loader, args, device, norm):
    """Full val with fixed noise, weighted by the number of valid latents (the original val averages per batch; here only for selection)."""
    model.eval(); tot = n = 0.0
    with fixed_noise(args.eval_fixed_noise_seed):
        for i, batch in enumerate(loader):
            if args.eval_batches > 0 and i >= args.eval_batches:
                break
            lat = latents_of(batch, vae, args, 0, device, norm)
            loss = forward_loss_events(model, lat, batch['texts'], batch['valid_latents'].to(device), *event_kw(batch, device))
            w = float(batch['valid_latents'].sum()); tot += float(loss) * w; n += w
    model.train()
    return tot / n


def main():
    T = settings()['training']
    ap = argparse.ArgumentParser()
    ap.add_argument('--inspect', action='store_true', help='only check configuration, source pins and data size; no training')
    ap.add_argument('--out-dir', type=Path)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--batch-size', type=int, default=T['batch_size'])
    ap.add_argument('--eval-every', type=int, default=T['eval_every'])
    ap.add_argument('--eval-batches', type=int, default=0, help='0 = the whole val split')
    ap.add_argument('--overfit-n', type=int, default=0, help='>0: train repeatedly on the first N items and evaluate on the same batch (diagnostics)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--stop-after-seconds', type=int, default=0)
    ap.add_argument('--stop-at-step', type=int, default=0, help='>0: save and exit at this step (for the resume-equivalence check)')
    ap.add_argument('--loader-global-rng', action='store_true', help='positive control of the checks only: the DataLoader gets no dedicated generator')
    ap.add_argument('--resume', type=Path, default=None)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    for k in ('lr', 'betas', 'weight_decay', 'warm_up_iter', 'milestones', 'lr_decay', 'ema_decay', 'eval_fixed_noise_seed'):
        setattr(args, k, T[k])
    args.betas = list(args.betas); args.milestones = list(args.milestones)
    args.latent_source = settings()['latent']['source']

    verify_component()
    cache = B0B.text_cache()
    if args.inspect:
        tr = FusionDataset('fullseq', 'train', cache); va = FusionDataset('fullseq', 'val', cache)
        print(json.dumps({'n_train': len(tr), 'n_val': len(va), 'model_kwargs': settings()['model_kwargs'], 'training': T,
                          'fusion': fusion_settings(), 'train_coverage': dict(tr.coverage), 'val_coverage': dict(va.coverage),
                          'component_sha256': component_fingerprint()}, ensure_ascii=False, indent=1)); return 0
    if not args.max_steps or args.max_steps < 1 or args.out_dir is None:
        ap.error('training requires an explicit positive --max-steps and --out-dir')
    args.out_dir = args.out_dir.resolve()
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and args.resume is None:
        ap.error('output directory is not empty; use a new directory or --resume')
    t0 = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    TU = upstream_train_utils()
    contract = LengthContract.load()
    tr = FusionDataset('fullseq', 'train', cache, args.overfit_n)
    va = tr if args.overfit_n else FusionDataset('fullseq', 'val', cache)
    col = lambda b: event_collate(b, contract)
    samp = DiscreteBucketBatchSampler([r['length'] for r in tr.rows], contract, args.batch_size, shuffle=True, seed=args.seed)
    composition = ({'diagnostic_overfit': args.overfit_n} if args.overfit_n else audit_full_train(tr, samp))
    vsamp = DiscreteBucketBatchSampler([r['length'] for r in va.rows], contract, args.batch_size, shuffle=False)
    vl = DataLoader(va, batch_sampler=vsamp, collate_fn=col, num_workers=args.workers)
    norm = load_feat141_norm(None, device=device)
    vae, vck = B0B.build_vae(device, norm)
    model = build_model(cache).to(device)
    ema_model = build_model(cache).to(device)                   # the original uses copy.deepcopy(model); here the same construction + loading the same initial parameters
    ema_model.load_state_dict(model.state_dict()); ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), betas=tuple(args.betas), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=args.milestones, gamma=args.lr_decay)
    it, epoch, batch_in_epoch = 0, 0, 0
    best = {'raw': float('inf'), 'ema': float('inf')}
    upstream_would_skip, hist = 0, []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=False)
        if ck.get('component_sha256') != component_fingerprint():
            raise SystemExit('resume: code / configuration version differs')
        if ck.get('training_contracts') != training_contracts():
            raise SystemExit('resume: data / text cache / VAE identity differs')
        for k in RESUME_KEYS:
            if ck['args'][k] != getattr(args, k):
                raise SystemExit(f'resume arguments differ from the checkpoint: {k} {ck["args"][k]} vs {getattr(args, k)}')
        model.load_state_dict(ck['model']); ema_model.load_state_dict(ck['ema_model'])
        opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        it, epoch, batch_in_epoch, best, upstream_would_skip, hist = (ck[k] for k in ('it', 'epoch', 'batch_in_epoch', 'best', 'upstream_would_skip', 'hist'))
        set_rng(ck['rng'])
        print(f'resumed from {args.resume}: it={it}', flush=True)
    meta = dict(args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, n_train=len(tr), n_val=len(va),
                trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad), vae_step=vck.get('step'),
                precision='fp32', component_sha256=component_fingerprint(), training_contracts=training_contracts(),
                upstream_sources=verify_sources(), train_composition=composition, host=os.uname().nodename,
                slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                device_name=torch.cuda.get_device_name() if device.type == 'cuda' else str(device))
    (args.out_dir / 'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != 'upstream_sources'}, ensure_ascii=False), flush=True)

    def save(path):
        atomic_save(dict(model=model.state_dict(), ema_model=ema_model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         it=it, epoch=epoch, batch_in_epoch=batch_in_epoch, best=best, upstream_would_skip=upstream_would_skip,
                         hist=hist, rng=rng_state(), args=meta['args'], component_sha256=component_fingerprint(),
                         training_contracts=training_contracts()), path)

    def save_best(kind, sd, val):
        atomic_save(dict(model=sd, kind=kind, it=it, val=val, args=meta['args'], component_sha256=component_fingerprint(),
                         training_contracts=training_contracts()), args.out_dir / f'best_{kind}.pt')

    model.train(); run_loss, gnorms = [], []
    while it < args.max_steps:
        samp.set_epoch(epoch, start_batch=batch_in_epoch)
        lg = None if args.loader_global_rng else torch.Generator().manual_seed(args.seed * 100003 + epoch)
        loader = DataLoader(tr, batch_sampler=samp, collate_fn=col, num_workers=args.workers, generator=lg)
        for batch in loader:
            it += 1                                                         # original train_ae_dit.py:192
            if it < args.warm_up_iter:
                TU.update_lr_warm_up(it, args.warm_up_iter, opt, args.lr)   # original :193-194
            lat = latents_of(batch, vae, args, epoch, device, norm)
            loss = forward_loss_events(model, lat, batch['texts'], batch['valid_latents'].to(device), *event_kw(batch, device))
            batch_in_epoch += 1
            if not torch.isfinite(loss):
                raise SystemExit(f'non-finite loss (it {it}), aborting')
            if float(loss) > 10.0:
                upstream_would_skip += 1                                     # the original skips the whole batch here (:224-241); here it is only counted
            loss.backward()
            gn = grad_norm(model)
            if not math.isfinite(gn):
                raise SystemExit(f'non-finite gradient (it {it}), aborting')
            opt.step(); sched.step(); opt.zero_grad()                       # original :246-248
            TU.update_ema(model, ema_model, args.ema_decay)                 # original :250
            run_loss.append(float(loss)); gnorms.append(gn)
            if it in (1, 50) or it % 100 == 0:
                print(json.dumps(dict(kind='progress', it=it, epoch=epoch, lr=opt.param_groups[0]['lr'], loss=float(loss),
                                      upstream_would_skip=upstream_would_skip, elapsed_s=round(time.time() - t0, 1)),
                                 ensure_ascii=False), flush=True)
            if it % args.eval_every == 0 or it == args.max_steps:
                vr = evaluate(model, vae, vl, args, device, norm)
                ve = evaluate(ema_model, vae, vl, args, device, norm)
                if not math.isfinite(vr) or not math.isfinite(ve):
                    raise SystemExit(f'non-finite validation loss: raw={vr}, EMA={ve}')
                rec = dict(it=it, train_loss=float(np.mean(run_loss)) if run_loss else None, val_raw=vr, val_ema=ve,
                           lr=opt.param_groups[0]['lr'], grad_norm_p95=float(np.percentile(gnorms, 95)) if gnorms else None,
                           upstream_would_skip=upstream_would_skip, ema_init_residual=args.ema_decay ** it,
                           elapsed_s=round(time.time() - t0, 1),
                           peak_mem_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device.type == 'cuda' else None)
                hist.append(rec); run_loss, gnorms = [], []
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                if vr < best['raw']:
                    best['raw'] = vr; save_best('raw', model.state_dict(), vr)
                if ve < best['ema']:
                    best['ema'] = ve; save_best('ema', ema_model.state_dict(), ve)
                save(args.out_dir / 'last.pt')
                (args.out_dir / 'history.json').write_text(json.dumps(hist, ensure_ascii=False, indent=1))
            if it >= args.max_steps:
                break
            if args.stop_at_step and it == args.stop_at_step:
                save(args.out_dir / 'last.pt'); print(f'reached --stop-at-step, saved and exiting at it={it}', flush=True); return 0
            if args.stop_after_seconds and time.time() - t0 > args.stop_after_seconds:
                save(args.out_dir / 'last.pt'); print(f'time budget reached, saved and exiting at it={it}', flush=True); return 0
        else:
            print(json.dumps(dict(kind='epoch_complete', epoch=epoch, it=it), ensure_ascii=False), flush=True)
            epoch += 1; batch_in_epoch = 0
            continue
    save(args.out_dir / 'last.pt')
    (args.out_dir / 'DONE').write_text(json.dumps(dict(it=it, best=best), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
