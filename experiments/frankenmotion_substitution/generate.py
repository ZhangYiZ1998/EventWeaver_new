#!/usr/bin/env python3
"""Generation for the FrankenMotion label-substitution experiment: each trained model is sampled with the requests of
its own label arm (as in training): F with the FrankenMotion local labels of the test split, E with the EventWeaver
events, C (caption only) with the F data and the local inputs fixed to 0 inside the model. The three arms share the
captions, lengths and noise seeds (same 1,596 test keyids, order and crop, same batches and seed).

Sampling follows the official eval_part.py: read_config(run_dir) -> instantiate(cfg.data, split) ->
DataLoader(shuffle=False) -> load_diffusion(..., ckpt) -> cache every batch on CPU, then pl.seed_everything(seed) ->
diffusion.batch_forward(batch, infos). The only difference is the output: no SMPL-H joints (the 141-D features are not
an official feature type); the first 141 dimensions of the de-normalised batch_forward output, cut to the valid length
(141-D RoMo-style features, 30 fps, first frame canonicalised). guidance 1.0 (official eval_part.yaml default).

Runs trained with this repository (train.py) are read as they are. Runs trained with the original research wrapper
(configuration targets d2_loss / d2_text / d2_callbacks, keys d2_root_weight / d2_zero_local) are translated with
RESEARCH_ALIASES to the classes of this repository (same computation). A run directory moved after training is
handled by rewriting its recorded run_dir prefix; --motions-dir / --shared-norm override the other absolute paths.

Outputs (--out-dir, must not exist or be empty): gen141.npy (sum(len) x 141 float32), offsets.npy (N x 2, [s, e)),
rows.jsonl (keyid, length, caption, request fingerprints), run_meta.json, DONE.json (written last).
The final weights are logs/checkpoints/last.ckpt of a finished run (DONE present); otherwise refused unless
--allow-unfinished (tests only).
usage: python -m experiments.frankenmotion_substitution.generate --run-dir RUN --out-dir OUT [--seed 0] [--device cuda]
       [--batch-size 64] [--limit N]"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from experiments.frankenmotion_substitution import paths

MD = 141
PKG = 'experiments.frankenmotion_substitution'
DIFFUSION_TARGET = f'{PKG}.fm_loss.GaussianDiffusionMasked'
RESEARCH_ALIASES = {
    'targets': {'d2_loss.GaussianDiffusionD2': DIFFUSION_TARGET,
                'd2_text.TextEmbeddingsFitRange': f'{PKG}.fm_text.TextEmbeddingsSharedPCA',
                'd2_callbacks.RNGState': f'{PKG}.fm_callbacks.RNGState',
                'd2_callbacks.StopAfterSeconds': f'{PKG}.fm_callbacks.StopAfterSeconds',
                'd2_callbacks.StepStats': f'{PKG}.fm_callbacks.StepStats'},
    'diffusion_keys': {'d2_root_weight': 'masked_root_weight', 'd2_zero_local': 'zero_local'},
}


def sha256(p, chunk=8 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def tensor_sha(t):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().float().numpy()).tobytes()).hexdigest()[:16]


def run_snapshot(run_dir: Path):
    """(relative path, size, mtime_ns) of every file of the run: must be unchanged by generation."""
    snap = []
    for root, dirs, files in os.walk(run_dir, followlinks=False):
        for f in files:
            p = Path(root) / f
            st = p.lstat()
            snap.append((str(p.relative_to(run_dir)), st.st_size, st.st_mtime_ns))
    return sorted(snap)


def translate(c: dict):
    """Research wrapper configuration -> this repository's classes; returns (config, list of translated items)."""
    done = []

    def walk(x, key=''):
        if isinstance(x, dict):
            return {k: walk(v, k) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if key == '_target_' and x in RESEARCH_ALIASES['targets']:
            done.append(x)
            return RESEARCH_ALIASES['targets'][x]
        return x
    c = walk(c)
    for old, new in RESEARCH_ALIASES['diffusion_keys'].items():
        if old in c['diffusion']:
            assert new not in c['diffusion'], (old, new)
            c['diffusion'][new] = c['diffusion'].pop(old)
            done.append(old)
    return c, done


def relocate(c: dict, old_run: str, new_run: str, overrides: dict):
    """Paths recorded at training time: the run_dir prefix is rewritten; motion directory / shared normalisation from
    overrides when given; every remaining absolute path must exist."""
    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, str) and (x == old_run or x.startswith(old_run + '/')):
            return new_run + x[len(old_run):]
        return x
    c = walk(c)
    if overrides.get('motions_dir'):
        c['data']['motion_loader']['base_dir'] = overrides['motions_dir']
    if overrides.get('shared_norm'):
        c['data']['text_encoder']['pca_artifact'] = overrides['shared_norm']
    for p in (c['data']['motion_loader']['base_dir'], c['data']['text_encoder']['pca_artifact']):
        assert Path(p).exists(), f'{p} recorded in config.json does not exist (use --motions-dir / --shared-norm)'
    return c


def setup(run_dir: Path, overrides: dict):
    """chdir to <run>/work (the official dataset reads paths relative to it), official code and this repository on
    sys.path; returns (cfg, translated items)."""
    from omegaconf import OmegaConf
    assert (run_dir / 'config.json').is_file(), run_dir
    code = paths.frankenmotion_root()
    assert (code / 'train_part.py').is_file(), f'FrankenMotion checkout not found at {code}'
    for p in (str(paths.REPO_ROOT), str(code)):
        if p not in sys.path:
            sys.path.insert(0, p)
    raw = json.loads((run_dir / 'config.json').read_text())
    c, done = translate(raw)
    c = relocate(c, raw['run_dir'], str(run_dir), overrides)
    os.chdir(run_dir / 'work')
    assert (Path('datasets/annotations') / c['data']['name'] / 'annotations/splits/test.txt').is_file(), \
        f'{run_dir}/work lacks the test split of {c["data"]["name"]}'
    cfg = OmegaConf.create(c)
    cfg.run_dir = str(run_dir)                       # as the official read_config does
    assert cfg.diffusion._target_ == DIFFUSION_TARGET, cfg.diffusion._target_
    cfg.data.condition = 't2m'
    return cfg, done


def build_batches(cfg, split: str, batch_size: int, num_workers: int, limit: int = 0):
    """Official dataset + collate; limit > 0 keeps the first limit test keyids. Returns (dataset, batches on CPU)."""
    from hydra.utils import instantiate
    from torch.utils.data import DataLoader
    ds = instantiate(cfg.data, split=split)
    assert not ds.is_training
    if limit:
        ds.keyids = ds.keyids[:limit]
    dl = DataLoader(ds, batch_size=batch_size, num_workers=num_workers, shuffle=False, collate_fn=ds.collate_fn)
    return ds, list(dl)


def generate_batch(model, batch, guidance: float, device: str):
    """The official eval_part call; returns the de-normalised B x T x 549 output on CPU."""
    import torch
    from src.tools.inference import move_batch_to_device
    b = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    for k in ('tx', 'tx_uncond_batch', 'txf'):
        if isinstance(b.get(k), dict):
            b[k] = dict(b[k])
    move_batch_to_device(b, device)
    lengths = b['length'].tolist()
    infos = {'all_texts': b.get('text'), 'all_lengths': lengths, 'output_lengths': lengths, 'split': 'test',
             'global_texts': b.get('global_text'), 'featsname': 'rifke141', 'guidance_weight': guidance}
    with torch.no_grad():
        return model.batch_forward(b, infos, progress_bar=None).cpu()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--guidance', type=float, default=1.0)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ckpt-name', default='last', help='logs/checkpoints/<name>.ckpt; the paper uses last')
    ap.add_argument('--limit', type=int, default=0, help='> 0: first N test samples only (tests)')
    ap.add_argument('--allow-unfinished', action='store_true', help='tests only: accept a run without DONE / another checkpoint')
    ap.add_argument('--motions-dir', default=None, help='override the 141-D motion directory recorded in config.json')
    ap.add_argument('--shared-norm', default=None, help='override the shared normalisation directory recorded in config.json')
    a = ap.parse_args(argv)
    out = Path(a.out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'refused: {out} exists and is not empty')
    run_dir = Path(a.run_dir).resolve()
    cfg, translated = setup(run_dir, {'motions_dir': a.motions_dir, 'shared_norm': a.shared_norm})
    finished = (run_dir / 'DONE').exists()
    if not finished and not a.allow_unfinished:
        raise SystemExit(f'refused: {run_dir} has no DONE (training not finished)')
    if a.ckpt_name != 'last' and not a.allow_unfinished:
        raise SystemExit('refused: generation uses last.ckpt')
    ckpt = run_dir / f'logs/checkpoints/{a.ckpt_name}.ckpt'
    assert ckpt.is_file(), ckpt
    snap0 = run_snapshot(run_dir) if finished else None
    t0 = time.time()

    import numpy as np
    import pytorch_lightning as pl
    import torch
    from src.tools.inference import load_diffusion
    ds, batches = build_batches(cfg, 'test', a.batch_size, a.num_workers, a.limit)
    model = load_diffusion(cfg, str(run_dir), a.ckpt_name, a.device)
    zero_local = bool(model.zero_local)
    pl.seed_everything(a.seed)                                   # as in the official eval_part: seed after caching the batches

    out.mkdir(parents=True, exist_ok=True)
    feats, rows = [], []
    for bi, batch in enumerate(batches):
        xs = generate_batch(model, batch, a.guidance, a.device)
        for i, (k, L) in enumerate(zip(batch['keyid'], batch['length'].tolist())):
            g = xs[i, :L, :MD].float().numpy()
            assert g.shape == (L, MD) and np.isfinite(g).all(), (k, g.shape)
            feats.append(g)
            rows.append({'i': len(rows), 'keyid': k, 'length': L, 'batch': bi,
                         'caption': batch['global_text'][i],
                         'req_local_sha': tensor_sha(batch['x'][i, :L, MD:] * batch['stats_mask'][i, :L, MD:]),
                         'req_caption_sha': tensor_sha(batch['tx']['x'][i])})
        print(f'[generate] batch {bi + 1}/{len(batches)} {time.time() - t0:.0f}s', flush=True)
    gen = np.concatenate(feats).astype(np.float32)
    lens = np.array([r['length'] for r in rows])
    offsets = np.stack([np.cumsum(lens) - lens, np.cumsum(lens)], 1).astype(np.int64)
    np.save(out / 'gen141.npy', gen)
    np.save(out / 'offsets.npy', offsets)
    with open(out / 'rows.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    code = paths.frankenmotion_root()
    here = Path(__file__).resolve()
    meta = {'run_dir': str(run_dir), 'labels': cfg.data.name, 'zero_local': zero_local, 'run_finished': finished,
            'research_config_translated': translated, 'ckpt': str(ckpt), 'ckpt_sha256': sha256(ckpt),
            'config_sha256': sha256(run_dir / 'config.json'), 'seed': a.seed, 'guidance': a.guidance,
            'batch_size': a.batch_size, 'limit': a.limit, 'split': 'test', 'n': len(rows), 'frames': int(gen.shape[0]),
            'device': a.device, 'torch': torch.__version__,
            'cuda_device': torch.cuda.get_device_name(0) if a.device == 'cuda' else None,
            'code_sha256': {'generate.py': sha256(here), 'fm_loss.py': sha256(here.parent / 'fm_loss.py'),
                            **{f'FrankenMotion/{p}': sha256(code / p) for p in
                               ('src/model/gaussian.py', 'src/tools/inference.py', 'src/data/text_motion.py')}},
            'argv': sys.argv if argv is None else argv, 'elapsed_s': round(time.time() - t0, 1),
            'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    (out / 'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    if snap0 is not None and run_snapshot(run_dir) != snap0:
        raise SystemExit(f'{run_dir} changed during generation')
    (out / 'DONE.json').write_text(json.dumps({'n': len(rows), 'gen141_sha256': sha256(out / 'gen141.npy'),
                                               'rows_sha256': sha256(out / 'rows.jsonl')}, indent=1))
    print(f'[generate] DONE labels={cfg.data.name} zero_local={zero_local} n={len(rows)} frames={gen.shape[0]} -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
