#!/usr/bin/env python3
"""Sample-level SMPL cache of the ruler libraries: every sample of the three splits (16,069) is read from AMASS once,
along the same path as build_141d.py (resample to 30 fps, Z-up -> Y-up, crop), and its parameters (global_orient 3 +
body_pose 63 + transl 3, float64) are stored for event_clips.py / seq_lib.py (avoids re-reading 22 GB of AMASS per clip).
Outputs <out>/{smpl69.npy (frames, 69) float64, offsets.npy (N + 1,), index.jsonl, BUILD_REPORT.json}.
Checks (always 3): C1 frames per sample = data141 frames; C2 6 samples: cache -> 141-D of the whole sample == data141
bitwise; C3 control: the same 6 with every left-hip axis-angle component + 0.1 rad differ from data141 (> 1e-3; the 141-D
features are invariant to horizontal translation, so translation cannot serve as the control).
usage: python -m experiments.frankenmotion_substitution.rulers.smpl_cache [--adapter DIR] [--data141 DIR] [--out DIR] [--workers 16]"""
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments.frankenmotion_substitution import motion as M
from experiments.frankenmotion_substitution import paths
from experiments.frankenmotion_substitution.rulers import common as C

A = None


def _work(k):
    global A
    if A is None:
        A = paths.annotations()
    m, b, e, _ = M.crop(M.amass_to_smpl30(A[k]['path']), A[k]['start'], A[k]['end'])
    return np.concatenate([m['global_orient'], m['body_pose'], m['transl']], axis=1).astype(np.float64)


def to141_whole(x):
    T = len(x)
    c = {'global_orient': x[:, :3], 'body_pose': x[:, 3:66], 'transl': x[:, 66:69], 'betas': np.zeros((T, 10)), 'n_frames': T}
    return C.clip_feat(c, 0, T - 1)


def main():
    w = paths.work_dir()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--adapter', type=Path, default=w / 'adapters/frankenmotion', help='label adapter output (its splits)')
    ap.add_argument('--data141', type=Path, default=w / 'data141')
    ap.add_argument('--out', type=Path, default=C.root() / 'smpl30_cache')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0, help='tests only: first N samples per split, into <out>_smoke')
    a = ap.parse_args()
    out = Path(str(a.out) + ('_smoke' if a.limit else ''))
    if (out / 'BUILD_REPORT.json').exists():
        raise SystemExit(f'{out} is already built; not overwritten')
    t0 = time.time()
    A_ = paths.annotations()
    ks = [k for s in ('train', 'val', 'test') for k in C.adapter_split_ids(a.adapter, s)[: a.limit or None]]
    d1 = C.data141_index(a.data141)
    lens = [d1[k][2] - d1[k][1] for k in ks]
    offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    out.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(out / 'smpl69.npy', mode='w+', dtype=np.float64, shape=(int(offs[-1]), 69))
    bad = []
    with Pool(a.workers) as pool:
        for i, (k, x) in enumerate(zip(ks, pool.imap(_work, ks, chunksize=8))):
            if len(x) != lens[i]:
                bad.append((k, len(x), lens[i]))
                continue
            arr[offs[i]:offs[i + 1]] = x
            if i % 2000 == 0:
                print(f'{i}/{len(ks)} {time.time() - t0:.0f}s', flush=True)
    arr.flush()
    del arr
    np.save(out / 'offsets.npy', offs)
    with open(out / 'index.jsonl', 'w') as fh:
        for k in ks:
            fh.write(json.dumps({'keyid': k, 'path': A_[k]['path'], 'start': A_[k]['start'], 'end': A_[k]['end']}) + '\n')
    arr = np.load(out / 'smpl69.npy', mmap_mode='r')
    pick = sorted(ks, key=lambda k: hashlib.sha256(('c2' + k).encode()).hexdigest())[:6]
    pos = {k: i for i, k in enumerate(ks)}
    c2, c3 = [], []
    for k in pick:
        x = np.asarray(arr[offs[pos[k]]:offs[pos[k] + 1]])
        f, s, e = d1[k]
        ref = np.asarray(f[s:e])
        c2.append(float(np.abs(to141_whole(x) - ref).max()))
        y = x.copy()
        y[:, 3:6] += 0.1
        c3.append(float(np.abs(to141_whole(np.ascontiguousarray(y)) - ref).max()))
    res = {'C1 frames per sample = data141 frames': not bad,
           'C2 6 samples: cache -> whole-sample 141-D == data141 (bitwise)': max(c2) == 0.0,
           'C3 control: left hip + 0.1 rad differs from data141 (> 1e-3)': min(c3) > 1e-3}
    for kk, v in res.items():
        print(('PASS ' if v else 'FAIL ') + kk, flush=True)
    rep = {'limit': a.limit, 'n_samples': len(ks), 'n_frames': int(offs[-1]), 'bad_examples': bad[:10], 'checks': res, 'n_pass': sum(res.values()),
           'n_total': len(res), 'C2_maxdiff': c2, 'C3_ctrl': c3, 'elapsed_s': round(time.time() - t0, 1)}
    (out / 'BUILD_REPORT.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"[smpl_cache] {rep['n_pass']}/{rep['n_total']}", flush=True)
    return 0 if rep['n_pass'] == rep['n_total'] == 3 else 1


if __name__ == '__main__':
    sys.exit(main())
