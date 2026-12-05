#!/usr/bin/env python3
"""Test-set generation of MotionLab + EventWeaver: the same caption pool, batch layout, batch seeds and bank contract as the MotionLab caption-only bank -> paired item by item.

- Structure follows scripts/generate_cmdm_event.py (time-budget segments, exit codes 0 / 75, per-batch receipts, DONE record);
  generator loading follows scripts/generate_motionlab.py (EMA key coverage, configuration, normaliser checks).
- Weights: the MotionLab trainer stores only best_ema.pt (selected by val_ema) -- the same as the MotionLab baseline (best_ema, select_metric val_ema);
  prepare reads history.json and writes the minima of val_raw / val_ema into the plan (if raw is lower, it is only recorded and the choice is unchanged, as for the baseline).
- Sampling: the same as the MotionLab baseline (upstream defaults cond_scale 2.5, 50 steps; SAMPLERS['motionlab']).
- Events: the Oracle / GT-derived events of the test rows come from EventFrameDataset('fullseq','test') of this component (same source and pairing rules as the part-latent model),
  compiled per frame for each batch; when force_mask selects the unconditional branch, the events become 0 as well.
- Pairing: prepare requires --pair-plan (the MotionLab baseline generation plan) and writes the plan only if rows / batches / seed / batch_size match item by item.

subcommands:
  prepare --run <new directory> --ml-run <MotionLab+EventWeaver training run> --pair-plan <baseline plan.json> [--probe K]
  run --plan <plan.json> [--device cuda|cpu]          cpu only for probe plans
"""
from __future__ import annotations

import argparse
import importlib.util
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
from eventweaver.common.generation import (B0E1_ROWS_SHA256, N_TEST, SAMPLERS, atomic_npz, batch_seed, caption_rows,  # noqa: E402
                                           digest, layout, sha, utc, write_json)

ARM = 'motionlab_event'
SAMPLER = dict(SAMPLERS['motionlab'], pairing_note='same sampling parameters as the MotionLab baseline bank')
EXIT_SEGMENT = 75


def ml_event():
    from eventweaver.backbones.motionlab.event_fusion import ml_event as mod
    return mod


def select_checkpoint(run):
    """One checkpoint file (e.g. the released weights), or a finished training run directory whose best_ema.pt
    must be the lowest val_ema in its history (the paper's rule)."""
    import torch
    run = Path(run).resolve()
    if run.is_file():
        ck = torch.load(run, map_location='cpu', weights_only=False)
        rec = dict(path=str(run), sha256=sha(run), step=int(ck['step']), weights='ema', select_metric='val_ema',
                   value=float(ck['val_ema']), component_sha256=ck['component_sha256'])
        del ck
        return rec
    if not (run/'DONE').is_file():
        raise ValueError(f'{run} has no DONE; training is not finished')
    p = run/'best_ema.pt'
    ck = torch.load(p, map_location='cpu', weights_only=False)
    hist = json.loads((run/'history.json').read_text())
    best_raw = min(hist, key=lambda r: r['val_raw']); best_ema = min(hist, key=lambda r: r['val_ema'])
    if int(ck['step']) != int(best_ema['step']) or abs(float(ck['val_ema']) - float(best_ema['val_ema'])) > 0:
        raise ValueError('best_ema.pt does not match the lowest val_ema recorded in history')
    rec = dict(path=str(p), sha256=sha(p), step=int(ck['step']), weights='ema', select_metric='val_ema',
               value=float(ck['val_ema']), component_sha256=ck['component_sha256'],
               history_min_val_raw=dict(step=best_raw['step'], value=best_raw['val_raw']),
               raw_lower_than_ema=bool(best_raw['val_raw'] < best_ema['val_ema']),
               rule_note='same rule as the MotionLab baseline: the trainer stores only best_ema (by val_ema); a lower raw is only recorded', done=json.loads((run/'DONE').read_text()))
    del ck
    return rec


def prepare(run, ml_run, pair_plan, probe, batch_size, seed=0):
    run = run.resolve()
    if run.exists():
        raise ValueError('The run directory must not exist yet')
    rows = caption_rows()
    if len(rows) != N_TEST or digest(rows) != B0E1_ROWS_SHA256:
        raise ValueError('the test caption pool differs from that of the part-latent pair')
    pool = digest(rows)
    base = json.loads(Path(pair_plan).read_text())
    if base['schema'] != 'eventweaver.d1.baseline_generation.v1' or 'motionlab' not in base['arms']:
        raise ValueError('--pair-plan is not a MotionLab baseline generation plan')
    full_batches = layout(rows, base['batch_size'])
    pairing = dict(pair_plan=str(Path(pair_plan).resolve()), pair_plan_sha256=sha(pair_plan),
                   rows_equal=base['rows_sha256'] == pool and base['probe'] == 0,
                   batches_equal=base['batches_sha256'] == digest(full_batches),
                   seed_equal=base['seed'] == seed, batch_size_equal=base['batch_size'] == batch_size,
                   sampler_equal=base['arms']['motionlab']['sampler'] == SAMPLERS['motionlab'])
    if not all(v for k, v in pairing.items() if k.endswith('_equal')):
        raise ValueError(f'cannot be paired item by item with the MotionLab baseline plan: {pairing}')
    if probe:
        order = sorted(range(len(rows)), key=lambda i: (rows[i]['length'], i))
        rows = [rows[i] for i in sorted(set(order[:probe] + order[-probe:]))]
    gen = select_checkpoint(ml_run)
    batches = layout(rows, batch_size)
    p = dict(schema='eventweaver.d1.motionlab_event_generation.v1', created_utc=utc(), split='test', probe=probe or 0,
             n=len(rows), pool_rows_sha256=pool, rows_sha256=digest(rows), seed=seed, trained_seed=0, batch_size=batch_size,
             dtype='float32', arms={ARM: dict(generator=gen, sampler=SAMPLER)}, batches_sha256=digest(batches), n_batches=len(batches),
             weight_rule='same rule as the MotionLab baseline: best_ema (lowest val_ema)', sampler_rule='same as the MotionLab baseline (upstream defaults), not tuned on test',
             condition_origin='Caption + Oracle/GT-derived Event Condition', pairing=pairing,
             event_label_sha256={sp: sha(_paths.data_root()/f'datasets/event/{sp}/clips.jsonl') for sp in ('train', 'mirror_train', 'val', 'test')},
             research_scope='MotionLab+EventWeaver test generation bank; finite values do not mean the generation quality is verified')
    run.mkdir(parents=True)
    write_json(run/'plan.json', p)
    write_json(run/'samples.json', rows)
    write_json(run/'batches.json', [dict(batch=bi, indices=b, seed=batch_seed(seed, bi, [rows[i]['key'] for i in b]))
                                    for bi, b in enumerate(batches)])
    print(json.dumps(dict(run=str(run), n=len(rows), n_batches=len(batches), probe=probe or 0, step=gen['step'], val_ema=gen['value'],
                          raw_lower_than_ema=gen.get('raw_lower_than_ema'), sha12=gen['sha256'][:12], pairing=pairing), ensure_ascii=False))


class MotionLabEventArm:
    """Loading as in scripts/generate_motionlab.py; sampling calls MotionLabEventModel.generate (with per-frame events)."""

    def __init__(self, spec, device):
        import torch
        M = ml_event()
        M.verify_component()
        self.M, self.torch, self.device, self.spec = M, torch, device, spec
        g = spec['generator']
        if sha(g['path']) != g['sha256']:
            raise ValueError('Checkpoint hash differs from the plan')
        ck = torch.load(g['path'], map_location='cpu', weights_only=False)
        if ck['step'] != g['step'] or ck['args']['unit'] != 'fullseq' or g['weights'] != 'ema':
            raise ValueError('Checkpoint step / unit / weight set differ from the plan')
        model = M.build_model()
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
        self.cache = M.text_cache()
        self.events_ds = M.EventFrameDataset('fullseq', 'test', self.cache)
        self.identity = dict(step=ck['step'], val_ema=ck['val_ema'], feat_norm_sha256=self.norm.sha256,
                             component_sha256=ck['component_sha256'], training_contracts=ck['training_contracts'])
        del ck

    def generate(self, texts, lengths, ids):
        torch, M, ds = self.torch, self.M, self.events_ds
        from eventweaver.latent.text_cond import TextConditionCache
        idx = self.cache.rows_for(texts)
        cond, mask = TextConditionCache.pad_rows([self.cache.emb_row(i) for i in idx])
        events = [ds.events[k] for k in ids]
        vectors = [torch.from_numpy(np.stack([ds.pooled(e.text) for e in ev]).copy()) if ev else torch.zeros(0, 768) for ev in events]
        w = M.compile_frame_weights(events, list(lengths), max(lengths))
        if w['valid'].sum(1).tolist() != list(lengths):
            raise ValueError('event compilation does not match the frame length')
        vec = M.pack_vectors(vectors, w['order'], w['weights'].shape[-1])
        self.last_event_stats = dict(known_part_frames=int(w['event_mask'].sum()),
                                     samples_without_events=int((~w['event_mask'].flatten(1).any(1)).sum()))
        x = self.model.generate(torch.from_numpy(cond).to(self.device), torch.from_numpy(mask).to(self.device),
                                torch.tensor(lengths, device=self.device), cond_scale=self.spec['sampler']['cond_scale'],
                                event_weights=w['weights'].to(self.device), event_vectors=vec.to(self.device),
                                event_mask=w['event_mask'].to(self.device))
        raw = self.norm.inverse(x).float().cpu()
        return [raw[i, :n] for i, n in enumerate(lengths)]


def run(plan_path, device):
    import torch
    plan_path = plan_path.resolve()
    p = json.loads(plan_path.read_text())
    if p['schema'] != 'eventweaver.d1.motionlab_event_generation.v1':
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
        gen = MotionLabEventArm(spec, dev)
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
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)       # after model initialisation, the RNG is reset independently for every batch (as the baseline)
            if dev.type == 'cuda':
                torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                motions = gen.generate(texts, lens, ids)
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
    a1.add_argument('--ml-run', type=Path, required=True); a1.add_argument('--pair-plan', type=Path, required=True)
    a1.add_argument('--probe', type=int, default=0); a1.add_argument('--batch-size', type=int, default=32)
    a1.add_argument('--seed', type=int, default=0, help='generation seed (the paper uses 0..19)')
    a2 = sub.add_parser('run'); a2.add_argument('--plan', type=Path, required=True); a2.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.cmd == 'prepare':
        prepare(a.run, a.ml_run, a.pair_plan, a.probe, a.batch_size, a.seed)
    else:
        sys.exit(run(a.plan, a.device))
