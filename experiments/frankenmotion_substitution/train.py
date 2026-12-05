#!/usr/bin/env python3
"""FrankenMotion training on one label arm: the official train() of FrankenMotion's train_part.py, called unchanged,
with the data and the following differences given as configuration overrides only:
  - data: dataset name = the label arm, 141-D motion directory, 30 fps, nfeats 141, max_seconds 20.04 (label_adapter.py);
  - denoiser input width 141 + 8 x 51 (official 205 + 8 x 51 = 613);
  - text encoder = fm_text.TextEmbeddingsSharedPCA (one fixed text PCA from the shared normalisation artifact);
  - diffusion = fm_loss.GaussianDiffusionMasked: loss averaged over valid elements only, x5 on the 141-D root dimensions
    (--root-dims; the official weight on the first 4 dimensions would fall on non-root dimensions of the 141-D features);
  - --zero-local (the caption-only arm C): the local-text dimensions of the denoiser input are 0 in training and inference;
  - run directory / logger: the official CSVLogger only (no wandb); the four official callbacks plus RNGState /
    StopAfterSeconds / StepStats (fm_callbacks.py);
  - the motion / text normalisation statistics are copied from the shared artifact (shared_norm.py) instead of being
    computed per run: both label arms are normalised identically.
The three arms of the paper: --labels frankenmotion (F), --labels eventweaver (E), --labels frankenmotion --zero-local (C);
1000 epochs, batch 64, seed 1234.
Resuming: run again with the same --run-dir and --resume (from <run_dir>/logs/checkpoints/last.ckpt).
Requires the FrankenMotion environment and checkout (scripts/fetch_frankenmotion.sh).
usage: python -m experiments.frankenmotion_substitution.train --labels frankenmotion|eventweaver --run-dir DIR
       --shared-norm DIR --shared-norm-sha256 SHA [--zero-local] [--text-cache DIR] [--adapter-dir DIR] [--motions-dir DIR]
       [--max-epochs 1000] [--stop-after-seconds S] [--resume]"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('FM_PROCESS_T0', repr(time.time()))

from experiments.frankenmotion_substitution import paths  # noqa: E402

N_PARTS = 8
PCA_DIM = 51
ROOT_DIMS = list(range(126, 141))            # the root block of the 141-D features (heading, velocities, height)
PKG = 'experiments.frankenmotion_substitution'
DIFFUSION_TARGET = f'{PKG}.fm_loss.GaussianDiffusionMasked'
TEXT_TARGET = f'{PKG}.fm_text.TextEmbeddingsSharedPCA'
# the callbacks of the official released FrankenMotion configuration (configs/trainer.yaml without the disabled EvalInTraining)
OFFICIAL_CALLBACKS = [
    {'_target_': 'pytorch_lightning.callbacks.ModelCheckpoint', 'filename': 'latest-{epoch}', 'every_n_epochs': 1,
     'save_top_k': 1, 'save_last': True},
    {'_target_': 'pytorch_lightning.callbacks.ModelCheckpoint', 'filename': 'latest-{epoch}', 'monitor': 'step', 'mode': 'max',
     'every_n_epochs': 500, 'save_top_k': -1, 'save_last': False},
    {'_target_': 'src.callback.progress.ProgressLogger', 'precision': 3},
    {'_target_': 'src.callback.tqdmbar.TQDMProgressBar'},
]
SHARED_STAT_FILES = ('motion_stats/mean.pt', 'motion_stats/std.pt', 'text_stats/mean.pt', 'text_stats/std.pt')


def code_dir() -> Path:
    c = paths.frankenmotion_root()
    assert (c / 'train_part.py').is_file(), f'FrankenMotion checkout not found at {c} (scripts/fetch_frankenmotion.sh)'
    return c


def build_workdir(run_dir: Path, source: str, adapter: Path, subset_train: int, subset_val: int, text_emb: Path):
    """<run_dir>/work/datasets/annotations/<source>/{annotations/{annotations.json ->, splits/}, text_embeddings ->}
    (the official dataset reads paths relative to the working directory). text_emb = the merged text cache (official
    rows + the EventWeaver texts, text_cache.py), used by both arms because the shared PCA was fitted on it."""
    for need in (adapter / 'annotations/annotations.json', text_emb / 'clip/clip.npy',
                 text_emb / 'clip/clip_index.json', adapter / 'annotations/splits/train.txt'):
        assert need.is_file(), f'missing input: {need}'
    ds = run_dir / 'work/datasets/annotations' / source
    (ds / 'annotations/splits').mkdir(parents=True, exist_ok=True)
    for link, target in ((ds / 'annotations/annotations.json', adapter / 'annotations/annotations.json'), (ds / 'text_embeddings', text_emb)):
        if link.is_symlink():
            assert os.readlink(link) == str(target), (link, os.readlink(link), target)
        else:
            os.symlink(target, link)
    n = {}
    for sp, k in (('train', subset_train), ('val', subset_val), ('test', 0)):
        ids = [l.strip() for l in (adapter / f'annotations/splits/{sp}.txt').read_text().splitlines() if l.strip()]
        if k > 0:
            ids = ids[:k]
        out = ds / f'annotations/splits/{sp}.txt'
        txt = '\n'.join(ids) + '\n'
        if out.exists():
            assert out.read_text() == txt, f'{out} differs from this call (a resumed run needs the same arguments)'
        else:
            out.write_text(txt)
        n[sp] = len(ids)
    return run_dir / 'work', n


def compose_cfg(a, run_dir: Path):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    ov = [
        f'dataset={a.labels}',
        f'run_dir={run_dir}',
        'motion_features=rifke141',
        'text_features=clip_part',
        'data.max_seconds=20.04',
        f'data.motion_loader.base_dir={a.motions_dir}',
        'data.motion_loader.fps=30.0',
        'data.motion_loader.nfeats=141',
        f'data.text_encoder._target_={TEXT_TARGET}',
        f'+data.text_encoder.pca_artifact={a.shared_norm}',
        f'data.text_encoder.pca={PCA_DIM}',
        'data.text_encoder.fps=30.0',
        f'data.text_encoder.base_dir=datasets/annotations/{a.labels}/text_embeddings',
        f'diffusion.denoiser.nfeats={141 + N_PARTS * PCA_DIM}',
        f'diffusion._target_={DIFFUSION_TARGET}', f'+diffusion.root_dims=[{",".join(map(str, a.root_dims))}]',
        '+diffusion.masked_root_weight=5.0',
        *(['+diffusion.zero_local=true'] if a.zero_local else []),
        f'trainer.max_epochs={a.max_epochs}',
        f'trainer.accelerator={a.accelerator}',
        f'dataloader.batch_size={a.batch_size}',
        f'dataloader.num_workers={a.num_workers}',
        f'seed={a.seed}',
    ]
    with initialize_config_dir(config_dir=str(code_dir() / 'configs'), version_base='1.3'):
        cfg = compose(config_name='train_part', overrides=ov)
    OmegaConf.set_struct(cfg, False)
    cfg.trainer.callbacks = [dict(c) for c in OFFICIAL_CALLBACKS] + [
        {'_target_': f'{PKG}.fm_callbacks.RNGState', 'enabled': not a.no_rng_restore},
        {'_target_': f'{PKG}.fm_callbacks.StopAfterSeconds', 'seconds': a.stop_after_seconds, 'run_dir': str(run_dir)},
        {'_target_': f'{PKG}.fm_callbacks.StepStats', 'run_dir': str(run_dir)},
    ]
    cfg.trainer.logger = [{'_target_': 'src.logger.csv.CSVLogger', 'save_dir': str(run_dir), 'name': 'logs'}]
    return cfg


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def bind_shared_norm(run_dir: Path, art: Path, manifest_sha: str, source: str, adapter: Path, text_emb: Path, resume: bool):
    """Binds the shared normalisation artifact to this run: (1) the MANIFEST sha must equal the one given; (2) every
    output file of the artifact matches the MANIFEST; (3) the text cache, the annotations and the train split of this
    arm are those the artifact was built from; (4) first segment: write the receipt fm_shared_norm.json and copy the
    four statistics files into the run (no symlinks); resumed segment: the receipt must be identical and the copies
    unchanged. Any mismatch -> SystemExit."""
    m_path = art / 'MANIFEST.json'
    if _sha(m_path) != manifest_sha:
        raise SystemExit(f'refused: the shared normalisation MANIFEST sha differs (given {manifest_sha[:12]})')
    m = json.loads(m_path.read_text())
    if m['subset']:
        raise SystemExit('refused: this artifact was built with --subset (a probe), not for training')
    for f, want in m['outputs'].items():
        if _sha(art / f) != want:
            raise SystemExit(f'refused: artifact file changed: {f}')
    for f in ('clip.npy', 'clip_index.json', 'clip_slice.npy'):
        if _sha(text_emb / 'clip' / f) != m['inputs'][f]:
            raise SystemExit(f'refused: the text cache {f} of this run differs from the artifact')
    if source not in m['sources']:
        raise SystemExit(f'refused: the artifact does not cover {source}')
    for f, key in (('annotations/annotations.json', f'{source}:annotations.json'), ('annotations/splits/train.txt', f'{source}:train.txt')):
        if _sha(adapter / f) != m['inputs'][key]:
            raise SystemExit(f'refused: {f} of {source} differs from the artifact')
    rec = {'artifact': str(art), 'manifest_sha256': manifest_sha}
    receipt = run_dir / 'fm_shared_norm.json'
    if resume:
        if not receipt.exists() or json.loads(receipt.read_text()) != rec:
            raise SystemExit('refused: the resumed segment uses another shared normalisation than the first')
    else:
        receipt.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    for f in SHARED_STAT_FILES:
        tgt = run_dir / f
        if tgt.is_symlink():
            raise SystemExit(f'refused: {tgt} is a symlink')
        if tgt.exists():
            if _sha(tgt) != m['outputs'][f]:
                raise SystemExit(f'refused: statistics file in the run changed: {tgt}')
        elif resume:
            raise SystemExit(f'refused: the resumed segment lacks {tgt}')
        else:
            tgt.parent.mkdir(exist_ok=True)
            shutil.copyfile(art / f, tgt)
            assert _sha(tgt) == m['outputs'][f]
    return m


RUN_PATH_KEYS = re.compile(r'(^run_dir|\.run_dir|\.save_dir|_normalizer\.base_dir)$')


def check_paths_inside(cfg_json, run_dir: Path):
    """An official resume rebuilds everything from config.json, whose run_dir / logs / normalisation statistics /
    callbacks are absolute paths. A copied or moved run directory would silently write to and read from the old one,
    so any such path outside the current run_dir is refused."""
    def walk(x, pre=''):
        if isinstance(x, dict):
            for k, v in x.items():
                yield from walk(v, f'{pre}.{k}' if pre else k)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                yield from walk(v, f'{pre}[{i}]')
        else:
            yield pre, x
    bad, n = [], 0
    for k, v in walk(cfg_json):
        if RUN_PATH_KEYS.search(k):
            n += 1
            if not (isinstance(v, str) and (v == str(run_dir) or v.startswith(str(run_dir) + '/'))):
                bad.append((k, v))
    assert n >= 5, f'only {n} run path keys found: the guard itself is broken'
    if bad:
        raise SystemExit(f'refused to resume: {len(bad)} paths in config.json are outside {run_dir} (directory copied or moved?): {bad[:4]}')


def main():
    w = paths.work_dir()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--labels', required=True, choices=('frankenmotion', 'eventweaver'))
    ap.add_argument('--adapter-dir', default=None, help='default: $EVENTWEAVER_FM_WORK/adapters/<labels>')
    ap.add_argument('--motions-dir', default=str(w / 'adapters/motions141'))
    ap.add_argument('--shared-norm', required=True, help='the shared normalisation artifact (shared_norm.py)')
    ap.add_argument('--shared-norm-sha256', required=True, help='sha256 of its MANIFEST.json')
    ap.add_argument('--text-cache', default=str(w / 'text_cache'), help='the merged text cache (text_cache.py), containing clip/')
    ap.add_argument('--zero-local', action='store_true', help='caption-only arm C: local-text inputs fixed to 0')
    ap.add_argument('--root-dims', default=','.join(map(str, ROOT_DIMS)))
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--max-epochs', type=int, default=1000)
    ap.add_argument('--stop-after-seconds', type=float, default=0)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--accelerator', default='gpu')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--subset-train', type=int, default=0, help='smoke tests only: first N train samples')
    ap.add_argument('--subset-val', type=int, default=0, help='smoke tests only: first N val samples')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--no-rng-restore', action='store_true', help='control of the resume check only')
    ap.add_argument('--print-config', action='store_true', help='compose and print the configuration (json), no training')
    a = ap.parse_args()
    a.adapter_dir = a.adapter_dir or str(w / 'adapters' / a.labels)
    a.root_dims = [int(x) for x in a.root_dims.split(',')]
    for k in ('adapter_dir', 'motions_dir', 'run_dir', 'text_cache', 'shared_norm'):
        setattr(a, k, str(Path(getattr(a, k)).resolve()))
    os.environ['FM_RNG_RESTORE'] = '0' if a.no_rng_restore else '1'
    os.environ['FM_STOP_AFTER_SECONDS'] = repr(float(a.stop_after_seconds))
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    code = code_dir()
    work, n = build_workdir(run_dir, a.labels, Path(a.adapter_dir), a.subset_train, a.subset_val, Path(a.text_cache))
    os.chdir(work)
    # the official modules (src.*, train_part) and this repository (Hydra targets experiments.*) by absolute path: the
    # working directory is now the run's work/
    sys.path[:0] = [str(code), str(paths.REPO_ROOT)]

    cfg = compose_cfg(a, run_dir)
    from omegaconf import OmegaConf
    if a.print_config:
        print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=1))
        return 0
    if a.resume:
        ck = run_dir / 'logs/checkpoints/last.ckpt'
        assert ck.is_file(), f'nothing to resume: {ck}'
        old = json.loads((run_dir / 'config.json').read_text())
        check_paths_inside(old, run_dir)
        if old['diffusion'].get('root_dims') != a.root_dims or bool(old['diffusion'].get('zero_local', False)) != a.zero_local:
            raise SystemExit(f"refused to resume: the first segment has root_dims={old['diffusion'].get('root_dims')} "
                             f"zero_local={old['diffusion'].get('zero_local', False)}, this call {a.root_dims} / {a.zero_local}")
        cfg.resume_dir = str(run_dir)
        cfg.ckpt = str(ck)
        stop = run_dir / 'STOPPED_BY_BUDGET.json'
        if stop.exists():
            stop.rename(run_dir / f'STOPPED_BY_BUDGET.{int(time.time())}.json')
    else:
        assert not (run_dir / 'config.json').exists(), f'{run_dir} already has config.json; add --resume'
    m = bind_shared_norm(run_dir, Path(a.shared_norm), a.shared_norm_sha256, a.labels, Path(a.adapter_dir), Path(a.text_cache), a.resume)
    with open(run_dir / 'fm_segments.jsonl', 'a') as f:
        f.write(json.dumps({'t0': float(os.environ['FM_PROCESS_T0']), 'resume': a.resume, 'argv': sys.argv,
                            'split_sizes': n, 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                            'shared_norm_manifest_sha256': a.shared_norm_sha256}) + '\n')

    import train_part                                          # the official entry point, unchanged
    import numpy as np
    arr = np.load(Path(a.shared_norm) / 'pca_arrays.npz')

    def shared_stats(dataset, requested_run):
        """Replaces the official per-run save_masked_stats (which would recompute the statistics of this arm only and
        overwrite the copies): checks that the PCA the dataset loaded and the copied statistics are the artifact's."""
        assert Path(requested_run).resolve() == run_dir.resolve(), requested_run
        assert np.array_equal(dataset.text_encoder.pca_components.components_, arr['components_'])
        assert np.array_equal(dataset.text_encoder.pca_components.mean_, arr['mean_'])
        for f in SHARED_STAT_FILES:
            assert _sha(run_dir / f) == m['outputs'][f], f
        print('[fm] shared normalisation: PCA and statistics are the artifact values', flush=True)
    train_part.save_masked_stats = shared_stats
    train_part.train(cfg)                                      # hydra.main wrapper: a cfg argument calls the task function
    print('[fm] train() returned')
    # DONE marker (generate.py requires it): no budget stop in this segment and the last epoch is max_epochs - 1
    stop = run_dir / 'STOPPED_BY_BUDGET.json'
    if stop.exists():
        print(f'[fm] segment stopped by the time budget: {stop.read_text()} -- run again with --resume')
        return 75
    last = json.loads((run_dir / 'fm_step_stats.jsonl').read_text().splitlines()[-1])['epoch']
    if last != a.max_epochs - 1:
        raise SystemExit(f'state mismatch: no budget stop, but the last epoch is {last}, not max_epochs - 1 = {a.max_epochs - 1}')
    (run_dir / 'DONE').write_text(json.dumps({'epochs': a.max_epochs, 'finished': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                                              'job': os.environ.get('SLURM_JOB_ID', '')}))
    print(f'[fm] DONE epochs={a.max_epochs}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
