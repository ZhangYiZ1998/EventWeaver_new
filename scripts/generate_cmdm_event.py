#!/usr/bin/env python3
"""Test-set generation of CMDM + EventWeaver: a copy of scripts/generate_cmdm.py with only model / event condition / component checks changed.

Differences from the CMDM baseline generation (everything else identical line by line, hence the same caption pool, batch layout and batch seeds -> paired item by item with the CMDM baseline bank):
1. model: eventweaver/backbones/cmdm/event_fusion (original CMDM DiT + event input fusion at x_embedder), loaded by path;
2. events: the Oracle / GT-derived events of the test rows come from FusionDataset('fullseq','test') (the same source as the part-latent +EventWeaver generation),
   compiled onto the latent grid per batch with compile_conditions; events are zeroed in the unconditional half batch (generate_events);
3. component checks: the MANIFEST of this component + its dependencies (CMDM baseline / fusion / part-latent) file by file; the training contract includes the sha of the event annotations.
The baseline docstring follows:

Test-set generation of the CMDM caption-only baseline: the same caption pool, batch layout, batch seeds and bank contract as the other baselines (eventweaver/common/generation.py).

- Weights: "lowest validation loss during training" -- prepare reads the val loss recorded by <cmdm-run>/best_raw.pt and best_ema.pt
  and takes the lower one (EMA on ties); file SHA, step and val loss go into the plan.
- Sampling: the official CMDM evaluation default cfg 3.0 (upstream conf/eval_ae_dit.yaml:12);
  the other sampling parameters (50 steps, pyramid, uncertainty_scale 2, chunk_size 0) are the construction defaults of eventweaver/backbones/cmdm/config.json.
- Model construction and loading follow eventweaver/backbones/cmdm/model.py (build_model / unpack) and the component check of train.py; latents are split back
  to 6x32 per item at the true length -> decoded by the frozen six-part VAE -> de-normalised, giving 141-D at the original scale.
- Time budget: reads the environment variable TB_DEADLINE_EPOCH; before starting the next batch, if the remaining time < 1.5 x the longest batch so far (at least 120 s),
  exits with 75 (segment done, work left); exits 0 when complete or when a DONE arm checks out; other errors exit non-zero (not 75).

subcommands:
  prepare --run <new directory> --cmdm-run <CMDM+EventWeaver training run> [--probe K] [--batch-size 32]
  run --plan <plan.json> [--device cuda|cpu]          cpu only for probe plans
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eventweaver import paths as _paths  # noqa: E402
from eventweaver.data.foundation import DATA_VERSION  # noqa: E402
from eventweaver.common.generation import (B0E1_ROWS_SHA256, N_TEST, atomic_npz, batch_seed, caption_rows,  # noqa: E402
                                           digest, layout, sha, utc, write_json)

ARM = 'cmdm_event'
SAMPLER = dict(cond_scale=3.0, source='upstream CMDM conf/eval_ae_dit.yaml:12 cfg 3.0; '
               'others are the model_kwargs construction defaults of eventweaver/backbones/cmdm/config.json (sampling_timesteps 50, pyramid, uncertainty_scale 2, chunk_size 0)')
EXIT_SEGMENT = 75


def cmdm_modules():
    from eventweaver.backbones.cmdm.event_fusion import model as CM
    from eventweaver.backbones.cmdm.event_fusion import train as TRAIN
    CM.setup()
    CM.TRAIN = TRAIN
    return CM


def select_checkpoint(run):
    """One checkpoint file (e.g. the released weights), or a finished training run directory, from which the
    checkpoint with the lower recorded validation loss of best_raw / best_ema is taken (the paper's rule)."""
    import torch
    run = Path(run).resolve()
    if run.is_file():
        ck = torch.load(run, map_location='cpu', weights_only=False)
        out = dict(path=str(run), sha256=sha(run), it=int(ck['it']), val=float(ck['val']), weights=ck['kind'],
                   component_sha256=ck['component_sha256'])
        del ck
        return out
    if not (run/'DONE').is_file():
        raise ValueError(f'{run} has no DONE; training is not finished')
    cands = {}
    for kind in ('raw', 'ema'):
        p = run/f'best_{kind}.pt'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        if ck['kind'] != kind:
            raise ValueError(f'{p} kind={ck["kind"]}')
        cands[kind] = dict(path=str(p), sha256=sha(p), it=int(ck['it']), val=float(ck['val']),
                           component_sha256=ck['component_sha256'])
        del ck
    pick = 'ema' if cands['ema']['val'] <= cands['raw']['val'] else 'raw'
    other = 'raw' if pick == 'ema' else 'ema'
    return dict(cands[pick], weights=pick, other=dict(cands[other], weights=other),
                done=json.loads((run/'DONE').read_text()))


def prepare(run, cmdm_run, probe, batch_size, seed=0):
    run = run.resolve()
    if run.exists():
        raise ValueError('The run directory must not exist yet')
    rows = caption_rows()
    if len(rows) != N_TEST or digest(rows) != B0E1_ROWS_SHA256:
        raise ValueError('the test caption pool differs from that of the part-latent pair')
    pool = digest(rows)
    if probe:
        order = sorted(range(len(rows)), key=lambda i: (rows[i]['length'], i))
        rows = [rows[i] for i in sorted(set(order[:probe] + order[-probe:]))]
    gen = select_checkpoint(cmdm_run)
    batches = layout(rows, batch_size)
    p = dict(schema='eventweaver.d1.cmdm_event_generation.v1', created_utc=utc(), split='test', probe=probe or 0,
             n=len(rows), pool_rows_sha256=pool, rows_sha256=digest(rows), seed=seed, trained_seed=0,
             batch_size=batch_size, dtype='float32', arms={ARM: dict(generator=gen, sampler=SAMPLER)},
             batches_sha256=digest(batches), n_batches=len(batches),
             weight_rule='lowest validation loss during training (the smaller of the val losses recorded by best_raw / best_ema)',
             sampler_rule='same as the CMDM baseline (upstream default cfg 3.0), not tuned on test',
             condition_origin='Caption + Oracle/GT-derived Event Condition',
             pairing='same caption pool, batch layout (layout, batch_size) and batch_seed as the CMDM baseline generation -> paired item by item',
             event_label_sha256={sp: sha(_paths.data_root()/f'datasets/event/{sp}/clips.jsonl') for sp in ('train', 'mirror_train', 'val', 'test')},
             research_scope='CMDM+EventWeaver test generation bank; finite values do not mean the generation quality is verified')
    run.mkdir(parents=True)
    write_json(run/'plan.json', p)
    write_json(run/'samples.json', rows)
    write_json(run/'batches.json', [dict(batch=bi, indices=b, seed=batch_seed(seed, bi, [rows[i]['key'] for i in b]))
                                    for bi, b in enumerate(batches)])
    print(json.dumps(dict(run=str(run), n=len(rows), n_batches=len(batches), probe=probe or 0,
                          weights=gen['weights'], it=gen['it'], val=gen['val'], sha12=gen['sha256'][:12],
                          other=(dict(weights=gen['other']['weights'], val=gen['other']['val'], it=gen['other']['it'])
                                 if 'other' in gen else None)),
                     ensure_ascii=False))


class CMDMArm:
    def __init__(self, spec, device):
        import torch
        self.torch, self.device = torch, device
        CM = cmdm_modules()
        from eventweaver.latent.feat_norm import load_feat141_norm
        from eventweaver.latent.data import LengthContract
        self.CM, self.ds = CM, LengthContract.load().downsample
        g = spec['generator']
        if sha(g['path']) != g['sha256']:
            raise ValueError('Checkpoint hash differs from the plan')
        ck = torch.load(g['path'], map_location='cpu', weights_only=False)
        if ck['kind'] != g['weights'] or int(ck['it']) != g['it']:
            raise ValueError('Checkpoint weight set / step differ from the plan')
        self.cache = CM.B0B.text_cache()
        from eventweaver.backbones.part_latent.event_fusion.data import FusionDataset
        from eventweaver.fusion.conditions import compile_conditions
        self.compile = compile_conditions
        self.events_ds = FusionDataset('fullseq', 'test', self.cache)       # Oracle events, the same source as the part-latent +EventWeaver generation
        model = CM.build_model(self.cache)
        model.load_state_dict(ck['model'], strict=True)
        self.model = model.to(device).eval()
        self.norm = load_feat141_norm(None, device=device)
        self.vae, vck = CM.B0B.build_vae(device, self.norm)
        self.identity = dict(it=int(ck['it']), val=float(ck['val']), weights=ck['kind'],
                             component_sha256=ck['component_sha256'], training_contracts=ck['training_contracts'],
                             feat_norm_sha256=self.norm.sha256, vae_step=vck.get('step'), downsample=self.ds)
        del ck

    def events_for(self, ids, lengths):
        torch = self.torch
        ds = self.events_ds
        events = [ds.events[k] for k in ids]                                  # a missing key raises KeyError
        vectors = [torch.from_numpy(np.stack([ds.pooled(e.text) for e in ev]).copy()) if ev else torch.zeros(0, 768)
                   for ev in events]
        aligned = self.compile(events, vectors, list(lengths), max(lengths))
        if aligned['valid'].sum(1).tolist() != [n//self.ds for n in lengths]:
            raise ValueError('event compilation does not match the latent length')
        return aligned['event_condition'].to(self.device), aligned['event_mask'].to(self.device), aligned

    def generate(self, texts, lengths, cond_scale, ids):
        torch = self.torch
        if any(n % self.ds for n in lengths):
            raise ValueError('frame length must be a multiple of the VAE downsampling factor')
        lat = torch.tensor([n//self.ds for n in lengths], device=self.device)
        feat, mask, aligned = self.events_for(ids, lengths)
        self.last_event_stats = dict(known_part_latents=int(mask.sum()), samples_without_events=int((~mask.flatten(1).any(1)).sum()))
        z = self.CM.generate_events(self.model, list(texts), lat, feat, mask, cond_scale=cond_scale)
        out = []
        for i, n in enumerate(lengths):   # decode only the latents of the true length per item
            x = self.norm.inverse(self.vae.decode(self.CM.unpack(z[i:i+1, :n//self.ds])))[0].float().cpu()
            out.append(x)
        return out


def run(plan_path, device):
    import torch
    plan_path = plan_path.resolve()
    p = json.loads(plan_path.read_text())
    if p['schema'] != 'eventweaver.d1.cmdm_event_generation.v1':
        raise ValueError('unknown plan')
    if device == 'cpu' and not p['probe']:
        raise ValueError('CPU is allowed for probe plans only')
    if device != 'cpu' and not torch.cuda.is_available():
        raise ValueError('an allocated CUDA device is required')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    rows = json.loads((plan_path.parent/'samples.json').read_text())
    batches = [b['indices'] for b in json.loads((plan_path.parent/'batches.json').read_text())]
    if digest(rows) != p['rows_sha256'] or digest(batches) != p['batches_sha256']:
        raise ValueError('samples or batches do not match the plan')
    out = plan_path.parent/ARM
    out.mkdir(exist_ok=True)
    import fcntl
    with (out/'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(p, plan_path, torch.device(device), rows, batches, out)


def run_locked(p, plan_path, dev, rows, batches, out):
    import torch
    from eventweaver.common.bank_contract import check_bank
    started = time.monotonic()
    deadline = float(os.environ['TB_DEADLINE_EPOCH']) if os.environ.get('TB_DEADLINE_EPOCH') else None
    plan_sha = sha(plan_path)
    expected = {r['key']: r['length'] for r in rows}
    if (out/'DONE.json').exists():
        done = json.loads((out/'DONE.json').read_text())
        if done['plan_sha256'] != plan_sha or sha(out/'bank.npz') != done['bank_sha256']:
            raise ValueError('existing DONE record does not match the current run')
        check_bank(out/'bank.npz', expected)
        print(json.dumps(dict(kind='already_done', arm=ARM)), flush=True)
        return 0
    spec = p['arms'][ARM]
    chunks = out/'batches'
    chunks.mkdir(exist_ok=True)
    pending = [bi for bi in range(len(batches)) if not ((chunks/f'{bi:05d}.npz').exists() and (chunks/f'{bi:05d}.json').exists())]
    gen = None
    if pending:
        if deadline is not None and deadline - time.time() < 300:
            print(json.dumps(dict(kind='segment_skipped', remaining_s=round(deadline - time.time()))), flush=True)
            return EXIT_SEGMENT
        gen = CMDMArm(spec, dev)
        startup = dict(arm=ARM, utc=utc(), host=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'),
                       task=os.environ.get('TB_TASK_ID'), plan_sha256=plan_sha, generator_sha256=spec['generator']['sha256'],
                       n=len(rows), batches=len(batches), pending=len(pending), sampler=spec['sampler'], dtype='float32',
                       device=str(dev), condition_origin='Caption + Oracle/GT-derived Event Condition', gt_motion_loaded=False,
                       gpu=torch.cuda.get_device_name() if dev.type == 'cuda' else None, identity=gen.identity)
        write_json(out/'startup.json', startup)
        print(json.dumps(dict(kind='startup', arm=ARM, host=startup['host'], gpu=startup['gpu'], n=len(rows),
                              pending=len(pending))), flush=True)
    records, result, slowest = [], {}, 0.0
    for bi, idx in enumerate(batches):
        ids = [rows[i]['key'] for i in idx]
        lens = [rows[i]['length'] for i in idx]
        texts = [rows[i]['text'] for i in idx]
        seed = batch_seed(p['seed'], bi, ids)
        path, receipt = chunks/f'{bi:05d}.npz', chunks/f'{bi:05d}.json'
        if path.exists() and receipt.exists():
            rec = json.loads(receipt.read_text())
            if (rec['plan_sha256'] != plan_sha or rec['arm'] != ARM or rec['seed'] != seed
                    or rec['ids'] != ids or sha(path) != rec['sha256']):
                raise ValueError('existing batch identity does not match')
        else:
            if deadline is not None and time.time() + max(120.0, 1.5*slowest) > deadline:
                print(json.dumps(dict(kind='segment_end', completed_batches=bi, total_batches=len(batches),
                                      remaining_s=round(deadline - time.time()))), flush=True)
                return EXIT_SEGMENT
            t0 = time.monotonic()
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if dev.type == 'cuda':
                torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                motions = gen.generate(texts, lens, spec['sampler']['cond_scale'], ids)
            feat = np.zeros((len(ids), max(lens), 141), np.float32)
            for j, (m, n) in enumerate(zip(motions, lens)):
                m = m.numpy()
                if m.shape != (n, 141) or not np.isfinite(m).all():
                    raise ValueError(f'invalid generated motion shape or values: {ids[j]} {m.shape}')
                feat[j, :n] = m
            atomic_npz(path, sample_ids=np.asarray(ids), lengths=np.asarray(lens, np.int32), feat141=feat)
            rec = dict(batch=bi, arm=ARM, ids=ids, seed=seed, sha256=sha(path), plan_sha256=plan_sha,
                       seconds=time.monotonic()-t0, events=gen.last_event_stats)
            write_json(receipt, rec)
            slowest = max(slowest, rec['seconds'])
            progress = dict(arm=ARM, utc=utc(), batch=bi, total_batches=len(batches), last_batch_seconds=rec['seconds'],
                            elapsed_seconds=time.monotonic()-started,
                            peak_mem_gib=torch.cuda.max_memory_allocated()/2**30 if dev.type == 'cuda' else None)
            write_json(out/'progress.json', progress)
            print(json.dumps(dict(kind='progress', **progress)), flush=True)
        check_bank(path, dict(zip(ids, lens)))
        with np.load(path, allow_pickle=False) as z:
            for j, (sid, n) in enumerate(zip(ids, lens)):
                result[sid] = z['feat141'][j, :n].copy()
        records.append(rec)
    ids = [r['key'] for r in rows]
    lens = np.asarray([r['length'] for r in rows], np.int32)
    bank = np.zeros((len(ids), int(lens.max()), 141), np.float32)
    for j, sid in enumerate(ids):
        bank[j, :lens[j]] = result[sid]
    atomic_npz(out/'bank.npz', sample_ids=np.asarray(ids), lengths=lens, feat141=bank,
               normalized=np.asarray(False), foundation_version=np.asarray(DATA_VERSION))
    check_bank(out/'bank.npz', expected)
    absmax = np.asarray([np.abs(a).max() for a in result.values()])
    done = dict(arm=ARM, utc=utc(), host=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'),
                plan_sha256=plan_sha, generator_sha256=spec['generator']['sha256'], codec_sha256=None,
                sampler=spec['sampler'], bank_sha256=sha(out/'bank.npz'), n=len(ids), normalized=False,
                all_finite=bool(np.isfinite(bank).all()), feat_absmax=float(absmax.max()),
                n_absmax_gt_1_9034=int((absmax > 1.9034398794174194).sum()),
                temporal_std_median=float(np.median([a.std(0).mean() for a in result.values()])),
                quality_verified=False, batches=records)
    write_json(out/'DONE.json', done)
    print(json.dumps(dict(kind='complete', arm=ARM, n=len(ids), feat_absmax=done['feat_absmax'],
                          n_absmax_gt_1_9034=done['n_absmax_gt_1_9034'],
                          temporal_std_median=done['temporal_std_median'])), flush=True)
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('prepare'); a1.add_argument('--run', type=Path, required=True)
    a1.add_argument('--cmdm-run', type=Path, required=True)
    a1.add_argument('--probe', type=int, default=0); a1.add_argument('--batch-size', type=int, default=32)
    a1.add_argument('--seed', type=int, default=0, help='generation seed (the paper uses 0..19)')
    a2 = sub.add_parser('run'); a2.add_argument('--plan', type=Path, required=True); a2.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.cmd == 'prepare':
        prepare(a.run, a.cmdm_run, a.probe, a.batch_size, a.seed)
    else:
        sys.exit(run(a.plan, a.device))
