#!/usr/bin/env python3
"""FrankenStein (16,097 samples) -> 141D at 30 fps, one array per sample, shared by both label sources.

Crop, then convert; no mirroring. The official 1-20 s filter is only recorded (official_filter_kept), no sample is removed.
Crop: b = int(start x 30), e = int(end x 30); an end one frame past the resampled length is clamped (end_clamped = 1).

Per-sample checks (all samples): Q1 body-rotation round trip < 1e-6; Q2 root rotation < 1e-4 and translation < 1e-3 m;
Q5 frames = e - b; Q6 all values finite. Subset check: Q4 in every AMASS subset with >= 20 samples, the share of samples
with median head-above-pelvis > 0.3 m is >= 0.8 (lying / crawling legitimately violates it, so it is not a per-sample
check). Positive control Q4ctrl: the first val sample of each AMASS subset, converted without Z-up -> Y-up, must all fail
the 0.3 m test. Sampled check (deterministic 5% by sha256 of the key): Q3 FK joint round trip < 1e-3 m.
Outputs <out>/{train,val,test}/{feat141.npy (float32, concatenated), offsets.npy, index.jsonl} and BUILD_REPORT.json.
usage: python -m experiments.frankenmotion_substitution.build_141d [--out DIR] [--procs N] [--limit N]
"""
import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from eventweaver.motion import repr141 as R141
from eventweaver.motion import smpl_tools as rt
from experiments.frankenmotion_substitution import motion as M
from experiments.frankenmotion_substitution import paths

FPS = M.FPS
Z10 = np.zeros(10)
A = None
SPL = None


def setup():
    global A, SPL
    A = paths.annotations()
    SPL = {k: s for s in ('train', 'val', 'test') for k in paths.split_ids(s)}


def control_keys(n_max=20):
    """First val sample (sorted key) of each AMASS subset, at most n_max."""
    seen, out = set(), []
    for k in sorted(paths.split_ids('val')):
        sub = A[k]['path'].split('/')[0]
        if sub not in seen:
            seen.add(sub); out.append(k)
        if len(out) == n_max:
            break
    return out


def in_r3_subset(k):
    return int(hashlib.sha256(k.encode()).hexdigest(), 16) % 20 == 0


def work(item):
    if A is None:
        setup()
    path, keys = item
    m30 = M.amass_to_smpl30(path)
    out = []
    for k in keys:
        a = A[k]
        m, b, e, clamped = M.crop(m30, a['start'], a['end'])
        T = e - b
        j = rt.smpl_forward(m['global_orient'], m['body_pose'], Z10, m['transl'])
        y_floor = float(j[:, :22, rt.UP_AXIS].min())                 # same convention as repr141.floor_height
        feat, aux = R141.to_141d(m, floor=y_floor, return_aux=True)
        rec = R141.from_141d(feat, y_floor=0.0)
        Bref = rt.axis_angle_to_matrix(m['body_pose'].reshape(-1, 3)).reshape(T, 21, 3, 3)
        q1 = float(np.abs(rec['body_rotmat'] - Bref).max())
        R_ref, p_ref = M.canon_reference(m, aux)
        q2r = float(np.abs(rec['root_rotmat'] - R_ref).max()); q2t = float(np.abs(rec['transl'] - p_ref).max())
        q4 = float(np.median(j[:, 15, rt.UP_AXIS] - j[:, 0, rt.UP_AXIS]))
        q3 = None
        if in_r3_subset(k):
            jr = rt.smpl_forward(rt.matrix_to_axis_angle(rec['root_rotmat']), rt.matrix_to_axis_angle(rec['body_rotmat']).reshape(T, 63), Z10, rec['transl'])
            jf = rt.smpl_forward(rt.matrix_to_axis_angle(R_ref), m['body_pose'], Z10, p_ref)
            q3 = float(np.abs(jr - jf).max())
        dur = a['end'] - a['start']
        meta = {'keyid': k, 'split': SPL[k], 'path': a['path'], 'source_fps': m30['src_fps'], 'source_frames': m30['src_frames'],
                'start_s': a['start'], 'end_s': a['end'], 'crop_start_f': b, 'crop_end_f': e, 'frames': T, 'end_clamped': clamped,
                'y_floor': y_floor, 'heading_c0': float(aux['c'][0]), 'mirrored': False,
                'official_filter_kept': bool(1.0 <= dur <= 20.0 and 'humanact12' not in a['path']),
                'q1': q1, 'q2_rot': q2r, 'q2_trans': q2t, 'q3': q3, 'q4_head_minus_pelvis': q4, 'finite': bool(np.isfinite(feat).all())}
        out.append((meta, feat))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', type=Path, default=None, help='default: $EVENTWEAVER_FM_WORK/data141')
    ap.add_argument('--procs', type=int, default=1)
    ap.add_argument('--limit', type=int, default=None, help='smoke test: the control samples + the first other keys')
    a = ap.parse_args()
    setup()
    out_dir = a.out or paths.work_dir() / 'data141'
    out_dir.mkdir(parents=True, exist_ok=True)
    ctrl = control_keys()
    keys = sorted(A)
    if a.limit:
        keys = sorted(ctrl) + [k for k in keys if k not in set(ctrl)][: max(0, a.limit - len(ctrl))]
    by_path = defaultdict(list)
    for k in keys:
        by_path[A[k]['path']].append(k)
    t0 = time.time()
    with Pool(a.procs) as pool:
        results = [r for chunk in pool.imap_unordered(work, sorted(by_path.items()), chunksize=4) for r in chunk]
    results.sort(key=lambda x: x[0]['keyid'])
    assert len(results) == len(keys), (len(results), len(keys))
    for s in ('train', 'val', 'test'):
        rs = [(m, f) for m, f in results if m['split'] == s]
        if not rs:
            continue
        (out_dir / s).mkdir(exist_ok=True)
        lens = np.array([f.shape[0] for _, f in rs], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lens)])
        np.save(out_dir / s / 'feat141.npy', np.concatenate([f for _, f in rs]).astype(np.float32))
        np.save(out_dir / s / 'offsets.npy', offsets)
        with open(out_dir / s / 'index.jsonl', 'w') as fo:
            for i, (m, _) in enumerate(rs):
                fo.write(json.dumps({**m, 'row': i, 'offset': int(offsets[i])}, ensure_ascii=False) + '\n')
    metas = [m for m, _ in results]
    sub = defaultdict(list)
    for m in metas:
        sub[m['path'].split('/')[0]].append(m['q4_head_minus_pelvis'] > 0.3)
    frac = {k: round(sum(v) / len(v), 4) for k, v in sorted(sub.items())}
    gated = {k: f for k, f in frac.items() if len(sub[k]) >= 20}
    q4 = {'n_fail': sum(f < 0.8 for f in gated.values()), 'n_gated_subsets': len(gated), 'frac_by_subset': frac,
          'n_samples_below_0.3': sum(not x for v in sub.values() for x in v),
          'below_0.3_keys': [[m['keyid'], round(m['q4_head_minus_pelvis'], 3)] for m in metas if m['q4_head_minus_pelvis'] <= 0.3][:40]}
    nf = 0
    for k in sorted(ctrl):
        a0 = A[k]
        mz, _, _, _ = M.crop(M.amass_to_smpl30(a0['path'], zup_to_yup=False), a0['start'], a0['end'])
        jz = rt.smpl_forward(mz['global_orient'], mz['body_pose'], Z10, mz['transl'])
        nf += int(not (np.median(jz[:, 15, rt.UP_AXIS] - jz[:, 0, rt.UP_AXIS]) > 0.3))
    q4ctrl = {'n_detected': nf, 'n': len(ctrl), 'n_fail': int(nf != len(ctrl))}
    q3 = [m['q3'] for m in metas if m['q3'] is not None]
    checks = {
        'Q1_body_rot_lt_1e-6': {'n_fail': sum(m['q1'] >= 1e-6 for m in metas), 'max': max(m['q1'] for m in metas)},
        'Q2_root_rot_lt_1e-4_trans_lt_1e-3': {'n_fail': sum(m['q2_rot'] >= 1e-4 or m['q2_trans'] >= 1e-3 for m in metas),
                                             'max_rot': max(m['q2_rot'] for m in metas), 'max_trans': max(m['q2_trans'] for m in metas)},
        'Q3_fk_lt_1e-3_subset': {'n_checked': len(q3), 'n_fail': sum(v >= 1e-3 for v in q3), 'max': max(q3) if q3 else None},
        'Q4_subset_head_above_pelvis_frac_ge_0.8': q4,
        'Q4ctrl_noyup_all_fail': q4ctrl,
        'Q5_frames': {'n_fail': sum(m['frames'] != m['crop_end_f'] - m['crop_start_f'] for m in metas)},
        'Q6_finite': {'n_fail': sum(not m['finite'] for m in metas)},
    }
    ok = all(c['n_fail'] == 0 for c in checks.values()) and len(q3) > 0
    rep = {'n_samples': len(metas), 'n_paths': len(by_path), 'by_split': {s: sum(m['split'] == s for m in metas) for s in ('train', 'val', 'test')},
           'frames_total': int(sum(m['frames'] for m in metas)), 'end_clamped': sum(m['end_clamped'] for m in metas),
           'official_filter_kept': sum(m['official_filter_kept'] for m in metas), 'control_keys': ctrl, 'limit': a.limit,
           'seconds': round(time.time() - t0, 1), 'checks': checks, 'all_ok': bool(ok),
           'decisions': '141D with height = transl_y - floor; 30 fps; crop then convert; no mirroring'}
    (out_dir / 'BUILD_REPORT.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: rep[k] for k in ('n_samples', 'by_split', 'all_ok')} | {'checks': {k: v['n_fail'] for k, v in checks.items()}}))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
