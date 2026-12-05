#!/usr/bin/env python3
"""Whole-sequence library of the sequence ruler, same layout as the event clip libraries.
- unit = the whole motion of one sample ([0, T - 1], T <= 601), text = caption_label; unknown captions are excluded
  (as in the official sequence-level protocol);
- not mirrored: the whole 141-D of data141 (equal to the clip conversion, event_clips check J5);
- mirrored for train only: common.SmplCache.sample(mirror=True) converted whole; caption with left / right and
  clockwise swapped;
- the >= 60-frame filter of the sequence ruler is applied by train.py; the library keeps everything.
Checks (always 5): S1 length = sample frames and <= 601; S2 offsets consistent; S3 sampled non-mirrored == data141
bitwise, mirrored clearly different (control); S4 mirrored captions with left / right words swapped, others unchanged;
S5 unknown excluded, splits disjoint. --limit N builds the first N samples per split into <out>_smoke.
usage: python -m experiments.frankenmotion_substitution.rulers.seq_lib [--adapter DIR] [--data141 DIR] [--smpl-cache DIR]
       [--out DIR] [--workers 8] [--limit N]"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments.frankenmotion_substitution import paths
from experiments.frankenmotion_substitution.rulers import common as C

MAXS = 601
CACHE = {}


def d141(d, split):
    idx = [json.loads(l) for l in open(d / split / 'index.jsonl')]
    off = np.load(d / split / 'offsets.npy')
    assert off.ndim == 1 and len(off) == len(idx) + 1
    return {m['keyid']: (int(a), int(b)) for m, a, b in zip(idx, off[:-1], off[1:])}, np.load(d / split / 'feat141.npy', mmap_mode='r')


def _mirror_work(item):
    k, cache_dir = item
    if cache_dir not in CACHE:
        CACHE[cache_dir] = C.SmplCache(Path(cache_dir))
    m = CACHE[cache_dir].sample(k, True)
    return C.clip_feat(m, 0, len(m['transl']) - 1)


def main():
    w = paths.work_dir()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--adapter', type=Path, default=w / 'adapters/frankenmotion', help='label adapter output (caption_label, splits)')
    ap.add_argument('--data141', type=Path, default=w / 'data141')
    ap.add_argument('--smpl-cache', type=Path, default=C.root() / 'smpl30_cache')
    ap.add_argument('--out', type=Path, default=None, help='default: $EVENTWEAVER_FM_WORK/rulers/sequences')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    out = Path(str(a.out or C.lib_dir('S')) + ('_smoke' if a.limit else ''))
    if (out / 'BUILD_REPORT.json').exists():
        raise SystemExit(f'{out} is already built; not overwritten')
    C.require_built(a.smpl_cache, 3)
    t0 = time.time()
    ann = json.load(open(a.adapter / 'annotations/annotations.json'))
    stats, rows_all = {}, {}
    for sp in ('train', 'val', 'test'):
        ids = C.adapter_split_ids(a.adapter, sp)[: a.limit or None]
        loc, F = d141(a.data141, sp)
        rows, unk = [], 0
        for k in ids:
            cap = ann[k]['caption_label']
            if cap in ('unknown', ''):
                unk += 1
                continue
            s, e = loc[k]
            rows.append({'clip_id': f'{k}_S', 'sample_id': k, 'local_text': cap, 'clip': [0, e - s - 1], 'n_frames': e - s, 'T_sample': e - s})
        stats[sp] = {'samples': len(ids), 'unknown_caption': unk, 'n': len(rows)}
        C.write_lib_split(out / sp, rows, (np.asarray(F[loc[r['sample_id']][0]:loc[r['sample_id']][1]], dtype=np.float32) for r in rows))
        rows_all[sp] = rows
        if sp == 'train':
            mrows = [{**r, 'clip_id': 'M' + r['clip_id'], 'sample_id': 'M' + r['sample_id'], 'local_text': C.swap_lr(r['local_text']),
                      'mirrored': True} for r in rows]

            def mfeats(items):
                with Pool(a.workers) as pool:
                    yield from pool.imap(_mirror_work, items, chunksize=4)
            C.write_lib_split(out / 'mirror_train', mrows, mfeats([(r['sample_id'], str(a.smpl_cache)) for r in rows]))
            rows_all['mirror_train'] = mrows
            stats['mirror_train'] = {'n': len(mrows)}
        print(f'[seq] {sp}: {stats[sp]}  {time.time() - t0:.0f}s', flush=True)

    res = {}
    lib = {sp: (np.load(out / sp / 'offsets.npy'), np.load(out / sp / 'feat141.npy', mmap_mode='r')) for sp in rows_all}
    res['S1 length = sample frames and <= 601'] = all(r['n_frames'] == r['T_sample'] <= MAXS for sp in rows_all for r in rows_all[sp])
    res['S2 offsets consistent with feat141'] = all(len(lib[sp][0]) == len(rows_all[sp]) and int(lib[sp][0][-1, 1]) == lib[sp][1].shape[0]
                                                   for sp in rows_all)
    s3, ctrl = [], []
    for sp in ('train', 'val', 'test'):
        loc, F = d141(a.data141, sp)
        for i in [0, len(rows_all[sp]) // 2, len(rows_all[sp]) - 1]:
            r = rows_all[sp][i]
            a0, b0 = lib[sp][0][i]
            s, e = loc[r['sample_id']]
            s3.append(float(np.abs(np.asarray(lib[sp][1][a0:b0]) - np.asarray(F[s:e])).max()))
    mo, mf = lib['mirror_train']
    for i in [0, len(rows_all['train']) // 2]:
        a0, b0 = lib['train'][0][i]
        a1, b1 = mo[i]
        ctrl.append(float(np.abs(np.asarray(lib['train'][1][a0:b0]) - np.asarray(mf[a1:b1])).max()))
    res['S3 non-mirrored == data141 whole (bitwise); mirrored differs (> 0.1)'] = max(s3) == 0.0 and min(ctrl) > 0.1
    has = [(r, m) for r, m in zip(rows_all['train'], rows_all['mirror_train']) if C.SWAP_RE.search(r['local_text'])]
    no = [(r, m) for r, m in zip(rows_all['train'], rows_all['mirror_train']) if not C.SWAP_RE.search(r['local_text'])]
    res['S4 mirrored captions: direction words swapped, others unchanged'] = len(has) > 0 and \
        all(m['local_text'] != r['local_text'] for r, m in has) and all(m['local_text'] == r['local_text'] for r, m in no)
    base = {sp: {r['sample_id'] for r in rows_all[sp]} for sp in ('train', 'val', 'test')}
    res['S5 unknown excluded; splits disjoint'] = all(r['local_text'] not in ('unknown', '') for sp in rows_all for r in rows_all[sp]) and \
        not (base['train'] & base['val']) and not (base['train'] & base['test']) and not (base['val'] & base['test'])
    for k, v in res.items():
        print(('PASS ' if v else 'FAIL ') + k, flush=True)
    rep = {'limit': a.limit, 'stats': stats, 'checks': res, 'n_pass': sum(res.values()), 'n_total': len(res),
           'check_info': {'S3_maxdiff': s3, 'S3_mirror_ctrl': ctrl, 'S4_n_with_lr_words': len(has)}, 'elapsed_s': round(time.time() - t0, 1)}
    (out / 'BUILD_REPORT.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"[seq_lib] {rep['n_pass']}/{rep['n_total']}", flush=True)
    return 0 if rep['n_pass'] == rep['n_total'] == 5 else 1


if __name__ == '__main__':
    sys.exit(main())
