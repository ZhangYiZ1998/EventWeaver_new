#!/usr/bin/env python3
"""Caption-only MotionLab test generation, paired with MotionLab+EventWeaver (scripts/generate_motionlab_event.py):
same caption pool, deterministic batch layout and per-batch seeds, so the two banks can be compared sample by sample.

  prepare --run <new dir> --checkpoint <best_ema.pt> [--probe K] [--batch-size 32]
  run --plan <run>/plan.json [--device cuda]

MotionLabArm, run and run_locked are the paper's generation code (MotionLab arm only).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import socket
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eventweaver import paths as _paths  # noqa: E402
from eventweaver.data.foundation import DATA_VERSION  # noqa: E402
from eventweaver.common.generation import (B0E1_ROWS_SHA256, N_TEST, SAMPLERS, atomic_npz, batch_seed, caption_rows,  # noqa: E402
                                           digest, layout, sha, utc, write_json)

ARM = 'motionlab'


def select_checkpoint(path):
    """A best_ema.pt written by eventweaver.backbones.motionlab.train (lowest val_ema), or the released weights."""
    import torch
    p = Path(path).resolve()
    ck = torch.load(p, map_location='cpu', weights_only=False)
    rec = dict(path=str(p), sha256=sha(p), step=int(ck['step']), weights='ema', select_metric='val_ema',
               value=float(ck['val_ema']))
    del ck
    return rec


def prepare(run, checkpoint, probe, batch_size, seed=0):
    """Same pool, probe selection, layout, seeds and plan fields as the paper's baseline plan (MotionLab arm only)."""
    run = run.resolve()
    if run.exists():
        raise ValueError('The run directory must not exist yet')
    rows = caption_rows()
    if len(rows) != N_TEST or digest(rows) != B0E1_ROWS_SHA256:
        raise ValueError('The test caption pool differs from the paper\'s')
    pool_digest = digest(rows)
    if probe:
        order = sorted(range(len(rows)), key=lambda i: (rows[i]['length'], i))
        keep = sorted(set(order[:probe] + order[-probe:]))
        rows = [rows[i] for i in keep]
    arms = {ARM: dict(generator=select_checkpoint(checkpoint), sampler=SAMPLERS[ARM])}
    batches = layout(rows, batch_size)
    p = dict(schema='eventweaver.d1.baseline_generation.v1', created_utc=utc(), split='test',
             probe=probe or 0, n=len(rows), pool_rows_sha256=pool_digest, rows_sha256=digest(rows),
             seed=seed, trained_seed=0, batch_size=batch_size, dtype='float32', arms=arms,
             batches_sha256=digest(batches), n_batches=len(batches),
             weight_rule='lowest validation loss during training (best_ema by val_ema)',
             sampler_rule='upstream default sampler settings; not tuned on test',
             condition_origin='Caption-only')
    run.mkdir(parents=True)
    (run/'logs').mkdir()
    write_json(run/'plan.json', p)
    write_json(run/'samples.json', rows)
    write_json(run/'batches.json', [dict(batch=bi, indices=b, seed=batch_seed(p['seed'], bi, [rows[i]['key'] for i in b]))
                                    for bi, b in enumerate(batches)])
    print(json.dumps(dict(run=str(run), n=len(rows), n_batches=len(batches), probe=probe or 0,
                          arms={a: {k: v['sha256'][:12] for k, v in s.items() if k != 'sampler'} for a, s in arms.items()}),
                     ensure_ascii=False))


class MotionLabArm:
    """Loads the EMA weights; sampling calls MotionLabModel.generate (eventweaver/backbones/motionlab/model.py);
    normalisation as in training (eventweaver/backbones/motionlab/train.py)."""

    def __init__(self, spec, device):
        import torch
        from eventweaver.backbones.motionlab import baseline as ml
        ml.setup()
        self.ml, self.torch, self.device, self.spec = ml, torch, device, spec
        g = spec['generator']
        if sha(g['path']) != g['sha256']:
            raise ValueError('Checkpoint hash differs from the plan')
        ck = torch.load(g['path'], map_location='cpu', weights_only=False)
        if ck['step'] != g['step'] or ck['args']['unit'] != 'fullseq' or g['weights'] != 'ema':
            raise ValueError('Checkpoint step / unit / weight set differ from the plan')
        model = ml.build_model()
        if model.cfg.__dict__ != ck['cfg'] or model.cfg.sampling_timesteps != spec['sampler']['sampling_timesteps']:
            raise ValueError('MotionLab configuration mismatch')
        state = model.state_dict()
        floating = {k for k, v in state.items() if v.is_floating_point()}
        if set(ck['ema']) != floating:
            raise ValueError('EMA keys do not cover the model')
        for k, v in ck['ema'].items():
            if v.shape != state[k].shape or not torch.isfinite(v).all():
                raise ValueError(f'invalid EMA tensor: {k}')
            state[k] = v.to(state[k].dtype)
        model.load_state_dict(state, strict=True)
        self.model = model.to(device).eval()
        from eventweaver.latent.feat_norm import load_feat141_norm
        self.norm = load_feat141_norm(None, device=device)
        if self.norm.sha256 != ck['training_contracts']['normalizer_sha256']:
            raise ValueError('normaliser differs from training')
        self.cache = ml.text_cache()
        self.identity = dict(step=ck['step'], val_ema=ck['val_ema'], feat_norm_sha256=self.norm.sha256,
                             component_sha256=ck['component_sha256'], training_contracts=ck['training_contracts'])
        del ck

    def generate(self, texts, lengths):
        torch = self.torch
        from eventweaver.latent.text_cond import TextConditionCache
        idx = self.cache.rows_for(texts)
        cond, mask = TextConditionCache.pad_rows([self.cache.emb_row(i) for i in idx])
        x = self.model.generate(torch.from_numpy(cond).to(self.device), torch.from_numpy(mask).to(self.device),
                                torch.tensor(lengths, device=self.device), cond_scale=self.spec['sampler']['cond_scale'])
        raw = self.norm.inverse(x).float().cpu()
        return [raw[i, :n] for i, n in enumerate(lengths)]


def run(plan_path, arm, device):
    import torch
    plan_path = plan_path.resolve()
    p = json.loads(plan_path.read_text())
    if p['schema'] != 'eventweaver.d1.baseline_generation.v1' or arm not in p['arms']:
        raise ValueError('unknown plan or arm')
    if device == 'cpu':
        if not p['probe']:
            raise ValueError('CPU generation is only allowed for probe plans')
    elif not torch.cuda.is_available():
        raise ValueError('an allocated CUDA device is required')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    rows = json.loads((plan_path.parent/'samples.json').read_text())
    batches = [b['indices'] for b in json.loads((plan_path.parent/'batches.json').read_text())]
    if digest(rows) != p['rows_sha256'] or digest(batches) != p['batches_sha256']:
        raise ValueError('samples or batches do not match the plan')
    out = plan_path.parent/arm
    out.mkdir(exist_ok=True)
    import fcntl
    with (out/'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(p, plan_path, arm, torch.device(device), rows, batches, out)


def run_locked(p, plan_path, arm, dev, rows, batches, out):
    import torch
    from eventweaver.common.bank_contract import check_bank
    started = time.monotonic()
    plan_sha = sha(plan_path)
    expected = {r['key']: r['length'] for r in rows}
    if (out/'DONE.json').exists():
        done = json.loads((out/'DONE.json').read_text())
        if done['plan_sha256'] != plan_sha or sha(out/'bank.npz') != done['bank_sha256']:
            raise ValueError('existing DONE record does not match the current run')
        check_bank(out/'bank.npz', expected)
        print(json.dumps(dict(kind='already_done', arm=arm)), flush=True)
        return
    spec = p['arms'][arm]
    gen = MotionLabArm(spec, dev)
    startup = dict(arm=arm, utc=utc(), host=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'),
                   plan_sha256=plan_sha, generator_sha256=spec['generator']['sha256'],
                   codec_sha256=spec.get('codec', {}).get('sha256'), n=len(rows), batches=len(batches),
                   sampler=spec['sampler'], dtype='float32', device=str(dev), condition_origin='Caption-only',
                   gt_motion_loaded=False, gpu=torch.cuda.get_device_name() if dev.type == 'cuda' else None,
                   identity=gen.identity)
    write_json(out/'startup.json', startup)
    print(json.dumps(dict(kind='startup', arm=arm, host=startup['host'], gpu=startup['gpu'], n=len(rows))), flush=True)
    chunks = out/'batches'
    chunks.mkdir(exist_ok=True)
    records, result = [], {}
    for bi, idx in enumerate(batches):
        ids = [rows[i]['key'] for i in idx]
        lens = [rows[i]['length'] for i in idx]
        texts = [rows[i]['text'] for i in idx]
        seed = batch_seed(p['seed'], bi, ids)
        path, receipt = chunks/f'{bi:05d}.npz', chunks/f'{bi:05d}.json'
        if path.exists() and receipt.exists():
            rec = json.loads(receipt.read_text())
            if (rec['plan_sha256'] != plan_sha or rec['arm'] != arm or rec['seed'] != seed
                    or rec['ids'] != ids or sha(path) != rec['sha256']):
                raise ValueError('existing batch identity does not match')
        else:
            t0 = time.monotonic()
            # after model initialisation, the RNG is reset independently for every batch
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if dev.type == 'cuda':
                torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                motions = gen.generate(texts, lens)
            if len(motions) != len(ids):
                raise ValueError('wrong number of generated samples')
            feat = np.zeros((len(ids), max(lens), 141), np.float32)
            for j, (m, n) in enumerate(zip(motions, lens)):
                m = m.numpy()
                if m.shape != (n, 141) or not np.isfinite(m).all():
                    raise ValueError(f'invalid generated motion shape or values: {ids[j]} {m.shape}')
                feat[j, :n] = m
            atomic_npz(path, sample_ids=np.asarray(ids), lengths=np.asarray(lens, np.int32), feat141=feat)
            rec = dict(batch=bi, arm=arm, ids=ids, seed=seed, sha256=sha(path), plan_sha256=plan_sha,
                       seconds=time.monotonic()-t0)
            write_json(receipt, rec)
        check_bank(path, dict(zip(ids, lens)))
        with np.load(path, allow_pickle=False) as z:
            for j, (sid, n) in enumerate(zip(ids, lens)):
                result[sid] = z['feat141'][j, :n].copy()
        records.append(rec)
        progress = dict(arm=arm, utc=utc(), completed_batches=bi+1, total_batches=len(batches),
                        completed_samples=len(result), total_samples=len(rows),
                        last_batch_seconds=rec['seconds'], elapsed_seconds=time.monotonic()-started,
                        peak_mem_gib=torch.cuda.max_memory_allocated()/2**30 if dev.type == 'cuda' else None)
        write_json(out/'progress.json', progress)
        print(json.dumps(dict(kind='progress', **progress)), flush=True)
    ids = [r['key'] for r in rows]
    lens = np.asarray([r['length'] for r in rows], np.int32)
    bank = np.zeros((len(ids), int(lens.max()), 141), np.float32)
    for j, sid in enumerate(ids):
        bank[j, :lens[j]] = result[sid]
    atomic_npz(out/'bank.npz', sample_ids=np.asarray(ids), lengths=lens, feat141=bank,
               normalized=np.asarray(False), foundation_version=np.asarray(DATA_VERSION))
    check_bank(out/'bank.npz', expected)
    temporal_std = np.asarray([a.std(0).mean() for a in result.values()])
    done = dict(startup, utc=utc(), bank_sha256=sha(out/'bank.npz'), seconds=time.monotonic()-started,
                n=len(ids), normalized=False, all_finite=bool(np.isfinite(bank).all()),
                feat_absmax=float(np.abs(bank).max()), temporal_std_median=float(np.median(temporal_std)),
                quality_verified=False, batches=records)
    write_json(out/'DONE.json', done)
    print(json.dumps(dict(kind='complete', arm=arm, n=len(ids), seconds=done['seconds'],
                          temporal_std_median=done['temporal_std_median'], feat_absmax=done['feat_absmax'])), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a2 = sub.add_parser('prepare'); a2.add_argument('--run', type=Path, required=True)
    a2.add_argument('--checkpoint', type=Path, required=True)
    a2.add_argument('--probe', type=int, default=0); a2.add_argument('--batch-size', type=int, default=32)
    a2.add_argument('--seed', type=int, default=0, help='generation seed (the paper uses 0..19)')
    a3 = sub.add_parser('run'); a3.add_argument('--plan', type=Path, required=True); a3.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.cmd == 'prepare':
        prepare(a.run, a.checkpoint, a.probe, a.batch_size, a.seed)
    else:
        run(a.plan, ARM, a.device)
