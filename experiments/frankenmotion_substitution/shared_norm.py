#!/usr/bin/env python3
"""Shared normalisation artifact of the FrankenMotion label-substitution experiment: both label arms (and the
caption-only arm) are trained and evaluated with this one artifact instead of fitting / computing their own
(the official train_part.py computes save_masked_stats per run and the official TextEmbeddings fits its own PCA, so two
arms would be normalised differently).

Contents (the official save_masked_stats formulas; data = the train split of the arms, identical motions and captions):
  - text PCA: --pca-texts (pca_texts.py: the train texts of both arms + the empty string) looked up in the merged text
    cache, PCA(51, random_state=seed) fitted once;
  - motion 141: masked mean / unbiased std over all train frames with the official float32 code (cat, masked sum /
    count, sum of squared differences / (count - 1)) on the full 549-wide feature rows of the first arm;
  - local text 8 x 51: union of the train frames of both arms, masked by the text masks, frame-weighted, per part
    (= the last 408 dimensions of the official motion_stats), float64 accumulation;
  - whole-sequence text 512: the whole-caption embedding of every train sample (identical between arms, asserted),
    sample mean and unbiased std (= the official text_stats), float64.
  mean = masked sum / max(count, 1), variance = unbiased / max(count - 1, 1), std = sqrt (as in the official code).
Deviations from a per-run official computation (listed in MANIFEST.deviations): text statistics accumulated in float64;
the dataset is read in non-training mode without preloading (the official first-segment statistics see a cache in
which training mode has replaced about one in ten whole-caption embeddings by unknown); fixed PCA random_state; data
range = the train split of both arms.
The MANIFEST records content hashes and paths relative to the work directory.

Outputs <out>/: pca.pkl, pca_arrays.npz, motion_stats/{mean,std}.pt (549), text_stats/{mean,std}.pt (512), MANIFEST.json
usage: python -m experiments.frankenmotion_substitution.shared_norm --text-cache DIR --pca-texts JSON
       --source frankenmotion=ADAPTER --source eventweaver=ADAPTER --out-dir DIR [--motions-dir DIR] [--subset N]"""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from experiments.frankenmotion_substitution import paths

N_PARTS, PCA_DIM, MOT = 8, 51, 141
STAT_FILES = ('motion_stats/mean.pt', 'motion_stats/std.pt', 'text_stats/mean.pt', 'text_stats/std.pt')
CHANNELS = ['action', 'trajectory', 'spine', 'head', 'left_arm', 'right_arm', 'left_leg', 'right_leg']


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def texts_sha(texts):
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()


def rel(p):
    return os.path.relpath(Path(p).resolve(), paths.work_dir().resolve())


class Acc:
    def __init__(self, d):
        self.s = np.zeros(d); self.q = np.zeros(d); self.n = np.zeros(d)

    def add(self, x, m):
        x = x.astype(np.float64); m = m.astype(np.float64)
        self.s += (x * m).sum(0); self.q += (x * x * m).sum(0); self.n += m.sum(0)

    def stats(self):
        mean = self.s / np.maximum(self.n, 1)
        var = (self.q - self.n * mean * mean) / np.maximum(self.n - 1, 1)
        return mean, np.sqrt(np.maximum(var, 0.0))


def official_motion_stats(xs, ms):
    """The motion part of the official save_masked_stats (train_part.py), same tensors and operations."""
    import torch
    motionfeats = torch.cat(xs, dim=0)
    motion_masks = torch.cat(ms, dim=0)
    xs.clear(); ms.clear()                       # memory only (3.25 M x 549 float32 = 7.1 GB per copy)
    masked_sum = torch.sum(motionfeats * motion_masks, dim=0)
    mask_count = torch.sum(motion_masks, dim=0)
    safe_count = torch.clamp(mask_count, min=1)
    mean_motionfeats = masked_sum / safe_count
    squared_diff = ((motionfeats - mean_motionfeats) ** 2) * motion_masks
    sum_squared_diff = torch.sum(squared_diff, dim=0)
    divisor = torch.clamp(mask_count - 1, min=1)
    std_motionfeats = torch.sqrt(sum_squared_diff / divisor)
    return mean_motionfeats, std_motionfeats


def main():
    w = paths.work_dir()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--text-cache', default=str(w / 'text_cache'), help='merged text cache with clip/ (text_cache.py)')
    ap.add_argument('--pca-texts', required=True)
    ap.add_argument('--source', action='append', required=True, help='name=adapter_dir (frankenmotion, eventweaver)')
    ap.add_argument('--motions-dir', default=str(w / 'adapters/motions141'))
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--subset', type=int, default=0, help='probe only: first N train samples per arm (not usable for training)')
    a = ap.parse_args()
    out = Path(a.out_dir).resolve()
    assert not out.exists(), f'{out} exists: not overwritten'
    out.mkdir(parents=True)
    import sklearn
    import torch
    from hydra.utils import instantiate
    from sklearn.decomposition import PCA
    from experiments.frankenmotion_substitution import train as TR
    code = TR.code_dir()
    sys.path[:0] = [str(code), str(paths.REPO_ROOT)]
    from experiments.frankenmotion_substitution import fm_text
    cache = Path(a.text_cache).resolve() / 'clip'
    srcs = {k: str(Path(v).resolve()) for k, v in (s.split('=', 1) for s in a.source)}
    if not a.subset:
        assert set(srcs) == {'frankenmotion', 'eventweaver'}, srcs

    # 1 fixed PCA
    t0 = time.time()
    emb = np.load(cache / 'clip.npy'); idx = json.load(open(cache / 'clip_index.json')); sl = np.load(cache / 'clip_slice.npy')
    texts = json.loads(Path(a.pca_texts).read_text())['texts']
    rows = fm_text.fit_rows(emb, idx, sl, texts)
    model = PCA(n_components=PCA_DIM, random_state=a.seed).fit(emb[rows].astype(np.float32))
    with open(out / 'pca.pkl', 'wb') as f:
        pickle.dump(model, f, protocol=4)
    np.savez(out / 'pca_arrays.npz', **{k: getattr(model, k) for k in fm_text.PCA_ARRAYS})
    man = {'version': 'fm_shared_norm_v1', 'sklearn_version': sklearn.__version__, 'torch_version': torch.__version__,
           'seed': a.seed, 'subset': a.subset, 'sources': sorted(srcs),
           'pca': {'n_components': PCA_DIM, 'n_rows_fit': len(rows), 'svd_solver_used': model._fit_svd_solver,
                   'explained_variance_ratio_sum': float(model.explained_variance_ratio_.sum())},
           'inputs': {'clip.npy': sha(cache / 'clip.npy'), 'clip_index.json': sha(cache / 'clip_index.json'),
                      'clip_slice.npy': sha(cache / 'clip_slice.npy'), 'pca_texts_content_sha256': texts_sha(texts),
                      'pca_texts_n': len(texts), 'text_cache_rel': rel(a.text_cache)},
           'outputs': {'pca_arrays.npz': sha(out / 'pca_arrays.npz'), 'pca.pkl': sha(out / 'pca.pkl')}}
    (out / 'MANIFEST.json').write_text(json.dumps(man, ensure_ascii=False, indent=1))   # the dataset below loads the PCA artifact
    print(f'[pca] {len(rows)} rows -> {PCA_DIM} components ({time.time() - t0:.0f}s)', flush=True)

    # 2 statistics over the train split of each arm
    loc = Acc(N_PARTS * PCA_DIM); glob = {}; counts = {}; mot_chk = {}; official = None
    for name, adir in srcs.items():
        adir = Path(adir)
        man['inputs'][f'{name}:annotations.json'] = sha(adir / 'annotations/annotations.json')
        man['inputs'][f'{name}:train.txt'] = sha(adir / 'annotations/splits/train.txt')
        run = out / 'work' / name
        work, n = TR.build_workdir(run, name, adir, a.subset, a.subset, Path(a.text_cache).resolve())
        os.chdir(work)
        ns = argparse.Namespace(labels=name, motions_dir=str(Path(a.motions_dir).resolve()), shared_norm=str(out),
                                root_dims=TR.ROOT_DIMS, zero_local=False, max_epochs=1, accelerator='cpu', batch_size=8,
                                num_workers=0, seed=a.seed, no_rng_restore=False, stop_after_seconds=0)
        cfg = TR.compose_cfg(ns, run)
        ds = instantiate(cfg.data, split='train', preload=False)
        ds.is_training = False                                     # no rand_mask / drop_cond, no rewrite of the cache
        assert np.array_equal(ds.text_encoder.pca_components.components_, model.components_)
        m_acc = Acc(MOT); g = {}; nfr = 0; t1 = time.time(); xs, ms = [], []
        for i, k in enumerate(ds.keyids):
            it = ds.load_keyid(k)
            x = it['x'].numpy(); msk = it['stats_mask'].numpy()
            assert x.shape[1] == MOT + N_PARTS * PCA_DIM and (msk[:, :MOT] == 1).all()
            m_acc.add(x[:, :MOT], msk[:, :MOT]); loc.add(x[:, MOT:], msk[:, MOT:]); nfr += x.shape[0]
            if official is None:
                xs.append(it['x']); ms.append(it['stats_mask'])
            gx = it['tx']['x'].numpy().reshape(-1)
            assert gx.shape == (512,)
            g[k] = gx
            ds._tx_cache.clear()                                   # no cache growth
            if (i + 1) % 2000 == 0:
                print(f'  [{name}] {i + 1}/{len(ds.keyids)}  {time.time() - t1:.0f}s', flush=True)
        if official is None:
            mm, msd = official_motion_stats(xs, ms)
            official = (mm[:MOT].clone(), msd[:MOT].clone(), name)
            del xs, ms, mm, msd
        glob[name] = g; counts[name] = {'n_train': len(ds.keyids), 'n_frames': nfr}; mot_chk[name] = m_acc
        print(f'[{name}] train {len(ds.keyids)} samples / {nfr} frames ({time.time() - t1:.0f}s)', flush=True)
    names = list(srcs); ref = names[0]
    for nm in names[1:]:
        assert counts[nm] == counts[ref], ('the arms differ in train samples / frames', counts)
        assert np.array_equal(mot_chk[nm].s, mot_chk[ref].s) and np.array_equal(mot_chk[nm].q, mot_chk[ref].q), 'the arms differ in motion'
        assert list(glob[nm]) == list(glob[ref]) and all(np.array_equal(glob[nm][k], glob[ref][k]) for k in glob[ref]), 'the arms differ in caption embeddings'
    lmean, lstd = loc.stats()
    G = np.stack([glob[ref][k] for k in glob[ref]]).astype(np.float64)
    gmean, gstd = G.mean(0), G.std(0, ddof=1)
    mmean, mstd, mfrom = official
    assert mmean.dtype == mstd.dtype == torch.float32 and torch.isfinite(mmean).all() and torch.isfinite(mstd).all()
    rmean, rstd = mot_chk[ref].stats()                              # float64 recomputation, reported only

    # 3 write
    for d in ('motion_stats', 'text_stats'):
        (out / d).mkdir()
    f32 = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)  # noqa: E731
    torch.save(torch.cat([mmean, f32(lmean)]), out / 'motion_stats/mean.pt')
    torch.save(torch.cat([mstd, f32(lstd)]), out / 'motion_stats/std.pt')
    torch.save(f32(gmean), out / 'text_stats/mean.pt')
    torch.save(f32(gstd), out / 'text_stats/std.pt')
    for f in STAT_FILES:
        man['outputs'][f] = sha(out / f)
    man['counts'] = counts
    man['motion_stats_from'] = f'official save_masked_stats formula, train split of {mfrom}'
    man['local_text_masked_frames_per_part'] = dict(zip(CHANNELS, [int(loc.n[i * PCA_DIM]) for i in range(N_PARTS)]))
    man['n_zero_std'] = {'motion': int((mstd == 0).sum()), 'local_text': int((lstd == 0).sum()), 'global': int((gstd == 0).sum())}
    man['motion_official_vs_float64_recompute'] = {'max_abs_diff_mean': float(np.abs(mmean.numpy() - rmean).max()),
                                                   'max_abs_diff_std': float(np.abs(mstd.numpy() - rstd).max())}
    man['deviations'] = ['text statistics accumulated in float64 (official: float32 concatenation)',
                         'non-training mode without preloading (the official first-segment statistics include cache entries rewritten by training mode)',
                         'PCA random_state fixed to seed (official: global numpy RNG)',
                         'data range = the train split of both label arms (official: the current arm)']
    shutil.rmtree(out / 'work')                                     # symlinks and split files only
    (out / 'MANIFEST.json').write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(json.dumps({k: man[k] for k in ('counts', 'n_zero_std', 'local_text_masked_frames_per_part', 'motion_official_vs_float64_recompute')},
                     ensure_ascii=False, indent=1))
    print('MANIFEST_SHA256', sha(out / 'MANIFEST.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
