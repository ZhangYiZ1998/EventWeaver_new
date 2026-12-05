#!/usr/bin/env python3
"""Paired B0/E1 native sampling; frozen generator components remain unchanged.

Reuses the paper's bucket/RNG -> generate -> VAE decode -> norm.inverse path.
Only metadata, cached text and (E1) frozen annotations are read: no GT motion
is loaded or encoded. Each common batch records the actual initial noise hash.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eventweaver.backbones.part_latent import baseline as b0
from eventweaver.data.foundation import DATA_VERSION  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def inputs(arm, split):
    b0.setup()
    if arm == 'b0':
        adapter = b0
    elif arm == 'e1':
        from eventweaver.backbones.part_latent.event_fusion import baseline as adapter
    else:
        raise ValueError(arm)
    adapter.verify_component()
    cache = adapter.text_cache()
    return adapter, adapter.BaselineDataset('fullseq', split, cache), cache


def common_batches(rows, batch_size):
    from eventweaver.latent.data import DiscreteBucketBatchSampler, LengthContract
    batches = list(DiscreteBucketBatchSampler([r['length'] for r in rows],
                   LengthContract.load(), batch_size, shuffle=False, drop_last=False))
    if sorted(i for batch in batches for i in batch) != list(range(len(rows))):
        raise ValueError('Sampling drops or duplicates rows')
    return batches


def batch_seed(seed, batch_id, ids):
    return int(digest({'seed': seed, 'batch': batch_id, 'ids': ids})[:8], 16) % (2**31)


def prepare_batch(ds, cache, indices, arm, device):
    """The inference-only equivalent of frozen collate, without motion tensors."""
    from eventweaver.latent.data import LengthContract
    from eventweaver.latent.text_cond import TextConditionCache
    contract = LengthContract.load()
    rows = [ds.rows[i] for i in indices]
    lengths = [r['length'] for r in rows]
    pads = {contract.bucket(n) for n in lengths}
    if len(pads) != 1:
        raise ValueError('Mixed length buckets')
    cond, mask = TextConditionCache.pad_rows([cache.emb_row(ds.text_rows[i]) for i in indices])
    kw = dict(conds=torch.from_numpy(cond).to(device),
              conds_mask=torch.from_numpy(mask).to(device),
              latent_lens=torch.tensor([n // contract.downsample for n in lengths], device=device))
    if arm == 'e1':
        from eventweaver.fusion.conditions import compile_conditions
        events = [ds.events[r['key']] for r in rows]
        vectors = [torch.from_numpy(np.stack([ds.pooled(e.text) for e in ev]).copy())
                   if ev else torch.zeros(0, 768) for ev in events]
        aligned = compile_conditions(events, vectors, lengths, pads.pop())
        if not torch.equal(aligned['valid'].sum(1), kw['latent_lens'].cpu()):
            raise ValueError('Event/latent length mismatch')
        kw.update(event_condition=aligned['event_condition'].to(device),
                  event_mask=aligned['event_mask'].to(device))
    return rows, kw


def load_ema(adapter, spec, device):
    path = Path(spec['checkpoint'])
    if sha(path) != spec['checkpoint_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck['step'] != spec['step'] or ck['args']['unit'] != 'fullseq':
        raise ValueError('Checkpoint step/unit mismatch')
    model = adapter.build_model()
    if model.cfg.__dict__ != ck['cfg']:
        raise ValueError('Model configuration mismatch')
    state = model.state_dict()
    floating = {k for k, v in state.items() if v.is_floating_point()}
    if set(ck['ema']) != floating:
        raise ValueError('EMA key coverage mismatch')
    for k, v in ck['ema'].items():
        if v.shape != state[k].shape or not torch.isfinite(v).all():
            raise ValueError(f'Invalid EMA tensor: {k}')
        state[k] = v.to(state[k].dtype)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), ck


def generate_record(model, kw, seed, cfg):
    # Reset AFTER model/VAE initialization, independently for each common batch.
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    noise = []
    original = model.forward_with_CFG

    def capture(x, *args, **kwargs):
        if not noise:
            # Before forward_with_CFG duplicates the CFG batch, x is native noise.
            a = x[:len(kw['latent_lens'])].detach().float().cpu().contiguous().numpy()
            noise.append(dict(shape=list(a.shape), sha256=hashlib.sha256(a.tobytes()).hexdigest()))
        return original(x, *args, **kwargs)

    model.forward_with_CFG = capture
    try:
        lat = model.generate(**kw, cond_scale=cfg)
    finally:
        model.forward_with_CFG = original
    if len(noise) != 1 or not torch.isfinite(lat).all():
        raise ValueError('Missing initial noise evidence or nonfinite latents')
    if getattr(model, '_aligned_ctx', None) is not None:
        raise ValueError('E1 condition context leaked after sampling')
    return lat, noise[0]


def run(plan_path, arm, device):
    plan_path = plan_path.resolve()
    p = json.loads(plan_path.read_text())
    if p['schema'] != 'eventweaver.d1.generation.v1':
        raise ValueError('Unknown plan')
    torch.set_num_threads(4)
    if device != 'cuda' or not torch.cuda.is_available():
        raise ValueError('Generation requires an allocated CUDA device')
    dev = torch.device(device)
    adapter, ds, cache = inputs(arm, p['split'])
    if digest(ds.rows) != p['rows_sha256'] or len(ds) != p['n']:
        raise ValueError('Caption pool changed')
    batches = common_batches(ds.rows, p['batch_size'])
    if digest(batches) != p['batches_sha256']:
        raise ValueError('Batch layout changed; paired noise is no longer guaranteed')
    out = plan_path.parent/arm
    out.mkdir(exist_ok=True)
    import fcntl
    with (out/'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return generate_locked(p, plan_path, arm, dev, adapter, ds, cache, batches, out)


@torch.no_grad()
def generate_locked(p, plan_path, arm, dev, adapter, ds, cache, batches, out):
    from eventweaver.common.bank_contract import check_bank
    from eventweaver.latent.feat_norm import load_feat141_norm
    started = time.monotonic()
    plan_sha = sha(plan_path)
    expected = {r['key']: r['length'] for r in ds.rows}
    if (out/'DONE.json').exists():
        done = json.loads((out/'DONE.json').read_text())
        if done['plan_sha256'] != plan_sha or sha(out/'bank.npz') != done['bank_sha256']:
            raise ValueError('Previous DONE evidence changed')
        check_bank(out/'bank.npz', expected)
        return
    model, ck = load_ema(adapter, p['arms'][arm], dev)
    norm = load_feat141_norm(None, device=dev)
    vae, _ = adapter.build_vae(dev, norm)
    startup = dict(arm=arm, utc=utc(), host=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'),
                   plan_sha256=plan_sha, checkpoint_sha256=p['arms'][arm]['checkpoint_sha256'],
                   step=ck['step'], n=len(ds), batches=len(batches), cfg=p['cfg'],
                   sampling_timesteps=model.sampling_timesteps, dtype='float32',
                   condition_origin='Caption-only' if arm == 'b0' else 'Oracle/GT-derived Condition',
                   condition_coverage=dict(ds.coverage) if arm == 'e1' else None,
                   feat_norm_sha256=norm.sha256, gt_motion_loaded=False,
                   gpu=torch.cuda.get_device_name(), training_contracts=ck['training_contracts'])
    write_json(out/'startup.json', startup)
    print(json.dumps(dict(kind='startup', **startup)), flush=True)
    chunks = out/'batches'; chunks.mkdir(exist_ok=True)
    records, result = [], {}
    for bi, indices in enumerate(batches):
        rows = [ds.rows[i] for i in indices]
        ids = [r['key'] for r in rows]; lens = [r['length'] for r in rows]
        seed = batch_seed(p['seed'], bi, ids)
        path = chunks/f'{bi:05d}.npz'; receipt = chunks/f'{bi:05d}.json'
        if path.exists() and receipt.exists():
            rec = json.loads(receipt.read_text())
            if (rec['plan_sha256'] != plan_sha or rec['arm'] != arm or rec['seed'] != seed
                    or rec['ids'] != ids or sha(path) != rec['sha256']):
                raise ValueError('Existing chunk identity mismatch')
        else:
            batch_started = time.monotonic()
            _, kw = prepare_batch(ds, cache, indices, arm, dev)
            lat, noise = generate_record(model, kw, seed, p['cfg'])
            raw = norm.inverse(vae.decode(lat)).float().cpu().numpy()
            if raw.shape[1] < max(lens) or not np.isfinite(raw).all():
                raise ValueError('Invalid decoded motion')
            for j, length in enumerate(lens):
                raw[j, length:] = 0
            atomic_npz(path, sample_ids=np.asarray(ids), lengths=np.asarray(lens, np.int32), feat141=raw)
            rec = dict(batch=bi, arm=arm, ids=ids, seed=seed, initial_noise=noise,
                       sha256=sha(path), plan_sha256=plan_sha,
                       seconds=time.monotonic()-batch_started)
            write_json(receipt, rec)
            del lat, raw, kw
        check_bank(path, dict(zip(ids, lens)))
        with np.load(path, allow_pickle=False) as z:
            chunk = z['feat141']
            for j, (sid, n) in enumerate(zip(ids, lens)):
                result[sid] = chunk[j, :n].copy()
        records.append(rec)
        progress = dict(arm=arm, utc=utc(), completed_batches=bi+1, total_batches=len(batches),
                        completed_samples=len(result), total_samples=len(ds), latest=rec,
                        elapsed_seconds=time.monotonic()-started,
                        peak_mem_gib=torch.cuda.max_memory_allocated()/2**30)
        write_json(out/'progress.json', progress)
        print(json.dumps(dict(kind='progress', **{k:v for k,v in progress.items() if k != 'latest'})), flush=True)
    # Export canonical caption-index order, independent of bucket traversal.
    ids = [r['key'] for r in ds.rows]; lens = np.asarray([r['length'] for r in ds.rows], np.int32)
    bank = np.zeros((len(ids), int(lens.max()), 141), np.float32)
    for j, sid in enumerate(ids):
        bank[j, :lens[j]] = result[sid]
    atomic_npz(out/'bank.npz', sample_ids=np.asarray(ids), lengths=lens, feat141=bank,
               normalized=np.asarray(False), foundation_version=np.asarray(DATA_VERSION))
    check_bank(out/'bank.npz', expected)
    temporal_std = np.asarray([a.std(0).mean() for a in result.values()])
    done = dict(startup, utc=utc(), bank_sha256=sha(out/'bank.npz'),
                seconds=time.monotonic()-started, n=len(ids), normalized=False,
                all_finite=bool(np.isfinite(bank).all()), feat_absmax=float(np.abs(bank).max()),
                temporal_std_median=float(np.median(temporal_std)),
                quality_verified=False, batches=records)
    write_json(out/'DONE.json', done)
    print(json.dumps(dict(kind='complete', arm=arm, n=len(ids), seconds=done['seconds'])), flush=True)


CONDITION_ORIGIN = {'b0': 'Caption-only', 'e1': 'Oracle/GT-derived Condition'}


def prepare(run_dir, checkpoints, seed=0, batch_size=32, cfg=3.0):
    """Write plan.json / samples.json / batches.json for paired B0/E1 test generation (the paper's plan fields).

    checkpoints: {'b0': path, 'e1': path}, either arm may be omitted. Both arms share the caption pool, the batch
    layout and the per-batch seeds batch_seed(seed, batch, ids), so their banks can be compared sample by sample.
    """
    run_dir = Path(run_dir).resolve()
    if run_dir.exists():
        raise ValueError('The run directory must not exist yet')
    if not checkpoints:
        raise ValueError('Give at least one checkpoint')
    torch.set_num_threads(4)
    specs, reference = {}, None
    for arm in sorted(checkpoints):
        adapter, ds, _ = inputs(arm, 'test')
        if reference is not None and reference != ds.rows:
            raise ValueError('Different B0/E1 caption pools')
        reference = ds.rows
        path = Path(checkpoints[arm]).resolve()
        ck = torch.load(path, map_location='cpu', weights_only=False)
        spec = dict(checkpoint=str(path), checkpoint_sha256=sha(path), step=int(ck['step']), weights='ema')
        del ck
        model, ck = load_ema(adapter, spec, torch.device('cpu'))
        spec['val_ema'] = ck['val_ema']
        spec['condition_origin'] = CONDITION_ORIGIN[arm]
        specs[arm] = spec
        del model, ck
    batches = common_batches(reference, batch_size)
    p = dict(schema='eventweaver.d1.generation.v1', created_utc=utc(), split='test', n=len(reference),
             seed=seed, trained_seed=0, cfg=cfg, batch_size=batch_size, dtype='float32',
             sampler='native pyramid FSS, sampling_timesteps=50, no prefix/chunking',
             rows_sha256=digest(reference), batches_sha256=digest(batches), n_batches=len(batches), arms=specs)
    run_dir.mkdir(parents=True)
    write_json(run_dir/'plan.json', p)
    write_json(run_dir/'samples.json', reference)
    write_json(run_dir/'batches.json', [dict(batch=bi, indices=idx,
               seed=batch_seed(p['seed'], bi, [reference[i]['key'] for i in idx])) for bi, idx in enumerate(batches)])
    print(json.dumps(dict(run=str(run_dir), n=len(reference), n_batches=len(batches), seed=seed,
                          arms={a: s['checkpoint_sha256'][:12] for a, s in specs.items()})))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('prepare', help='write a generation plan')
    a1.add_argument('--run', type=Path, required=True)
    a1.add_argument('--b0-checkpoint', type=Path, help='caption-only part-latent weights (best_ema.pt)')
    a1.add_argument('--e1-checkpoint', type=Path, help='part-latent +EventWeaver weights (best_ema.pt)')
    a1.add_argument('--seed', type=int, default=0, help='generation seed (the paper uses 0..19)')
    a1.add_argument('--batch-size', type=int, default=32)
    a2 = sub.add_parser('run', help='generate one arm of a plan')
    a2.add_argument('--plan', type=Path, required=True)
    a2.add_argument('--arm', choices=['b0', 'e1'], required=True)
    a2.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.cmd == 'prepare':
        prepare(a.run, {k: v for k, v in (('b0', a.b0_checkpoint), ('e1', a.e1_checkpoint)) if v}, a.seed, a.batch_size)
    else:
        run(a.plan, a.arm, a.device)
