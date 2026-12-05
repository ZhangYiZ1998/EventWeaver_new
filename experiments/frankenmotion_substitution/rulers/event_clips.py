#!/usr/bin/env python3
"""Event clip library of one ruler (cross evaluation: each event-level ruler is trained on clips of one label source).
Output layout = the HumanML3D event clip library read by eventweaver/evaluation/event_tmr.

--labels frankenmotion: the FrankenMotion local labels (8 channels). Channels of one sample with the same window and
    the same text form one clip; text = "channel[, channel]: label" (the side is in the channel name, not in the text).
    Labels shorter than one frame (e.g. 0-1/60 s; official text_part.py converts with int((end - start) x fps) -> 0
    frames, never seen by the FrankenMotion model) are skipped and counted.
--labels eventweaver: the EventWeaver events (Judge windows from the extraction events ev_{split}.jsonl + local_text
    of the parser export events.jsonl): one event with a window and not an end state = one clip, text = local_text.
    (Not the compiled per-channel labels of labels.py.)
Common rules:
  - window (closed frame indices, 30 fps, within the sample) -> fit(s, e, T, trim=True) (the HumanML3D clip rule,
    EventGeter's eventgeter/extraction/clean/a1_consts.py): shorter than 40 frames is extended symmetrically to >= 40 and a multiple
    of 4, one-sided at a boundary, at most 3 frames trimmed near the whole sample; samples shorter than 40 frames drop;
  - clips longer than 300 frames after fitting are excluded and counted;
  - 141-D: crop, then convert (the build_141d path, then crop to the clip, floor inside the clip);
  - mirroring for train only: official flip_pose + negated x translation (common.SmplCache.sample); text left / right,
    leftward / rightward, clockwise / counterclockwise swapped; FrankenMotion channel names left_* <-> right_*; mirrored
    clip / sample ids are prefixed with 'M'.
Outputs <out>/{train,mirror_train,val,test}/{clips.jsonl, offsets.npy (N, 2), feat141.npy}, <out>/BUILD_REPORT.json.
Checks J1-J10 (count fixed, with positive controls) in checks(); --limit N builds the first N samples per split into <out>_smoke.
usage: python -m experiments.frankenmotion_substitution.rulers.event_clips --labels frankenmotion|eventweaver
       [--adapter DIR] [--events-dir DIR --export FILE] [--data141 DIR] [--smpl-cache DIR] [--out DIR] [--workers 8] [--limit N]"""
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from eventweaver import eventgeter_bridge
from eventweaver.motion import smpl_tools as rt
from experiments.frankenmotion_substitution import paths
from experiments.frankenmotion_substitution.labels import frames_index

_A1 = eventgeter_bridge.module('eventgeter.extraction.clean.a1_consts')   # the HumanML3D event-clip window rule
MINF, QF, fit = _A1.MIN, _A1.Q, _A1.fit
from experiments.frankenmotion_substitution.rulers import common as C

MAXF = 300
assert (MINF, QF) == (40, 4), (MINF, QF)
CACHE = {}


def f_candidates(ann_k, T):
    """FrankenMotion: local labels that are not unknown and not the whole-sequence caption; channels with the same
    (window, text) merged. Returns ([(b, e_closed, text, info)], number of labels shorter than one frame)."""
    groups, n_zero = {}, 0
    for sg in ann_k['annotations']:
        if sg['bodypart'] == 'sequence_caption' or sg['text'] == 'unknown':
            continue
        assert sg['bodypart'] in C.CHANNELS, sg['bodypart']
        b = int(round(sg['start'] * C.FPS))
        e = min(int(round(sg['end'] * C.FPS)), T) - 1
        if e < b:
            n_zero += 1
            continue
        assert 0 <= b <= e < T, (b, e, T)
        groups.setdefault((b, e, sg['text']), []).append(sg['bodypart'])
    out = []
    for (b, e, label), chs in sorted(groups.items()):
        assert len(set(chs)) == len(chs), chs
        out.append((b, e, C.f_text(chs, label), {'channels': sorted(chs, key=C.CHANNELS.index), 'label': label}))
    return out, n_zero


def e_candidates(ev_line, export_rec, T):
    """EventWeaver: the selection of labels.compile_sample (end states and events without a window skipped), one per event."""
    exp = export_rec['events']
    evs = ev_line['result']['events']
    assert len(exp) == len(evs), 'parser export and extraction differ in the number of events'
    out = []
    for i, e in enumerate(evs):
        if e.get('end_state') or not e.get('window'):
            continue
        b, t = int(e['window'][0]), min(int(e['window'][1]), T - 1)
        assert 0 <= b <= t < T, (b, t, T)
        out.append((b, t, exp[i]['local_text'], {'event_idx': i, 'verb': e['verb'], 'window_raw': e['window']}))
    return out


def mirror_text(ruler, text, info):
    if ruler == 'F':
        chs = [C.CH_MIRROR.get(c, c) for c in info['channels']]
        return C.f_text(chs, C.swap_lr(info['label'])), {**info, 'channels': sorted(chs, key=C.CHANNELS.index), 'label': C.swap_lr(info['label'])}
    return C.swap_lr(text), info


def plan(a, ruler, split, T):
    ids = C.adapter_split_ids(a.adapter, split)
    if a.limit:
        ids = ids[:a.limit]
    if ruler == 'F':
        ann = json.load(open(a.adapter / 'annotations/annotations.json'))
        fc = {k: f_candidates(ann[k], T[k]) for k in ids}
        cands, n_zero = {k: v[0] for k, v in fc.items()}, sum(v[1] for v in fc.values())
    else:
        exp = {r['record_id']: r for r in map(json.loads, open(a.export))}
        ev = {}
        for l in open(a.events_dir / f'ev_{split}.jsonl'):
            r = json.loads(l)
            assert r['sample_id'] not in ev, r['sample_id']
            ev[r['sample_id']] = r
        miss = [k for k in ids if k not in ev]
        assert not miss, f'{split}: {len(miss)} samples without extraction events, e.g. {miss[:5]}'
        cands, n_zero = {k: e_candidates(ev[k], exp[ev[k]['record_id']], T[k]) for k in ids}, 0
    rows, stat = [], {'candidates': 0, 'nofit': 0, 'over300': 0, 'zero_len_skipped': n_zero}
    for k in ids:
        for j, (b, e, text, info) in enumerate(cands[k]):
            stat['candidates'] += 1
            f = fit(b, e, T[k], trim=True)
            if f is None:
                stat['nofit'] += 1
                continue
            if f[1] - f[0] + 1 > MAXF:
                stat['over300'] += 1
                continue
            rows.append({'clip_id': f'{k}_{ruler}{j:03d}', 'sample_id': k, 'local_text': text, 'window': [b, e],
                         'clip': [int(f[0]), int(f[1])], 'n_frames': int(f[1] - f[0] + 1), 'T_sample': T[k], **info})
    return rows, stat


def _work(item):
    k, clips, mirror, cache_dir = item
    if cache_dir not in CACHE:
        CACHE[cache_dir] = C.SmplCache(Path(cache_dir))
    m = CACHE[cache_dir].sample(k, mirror)
    return [C.clip_feat(m, c[0], c[1]) for c in clips]


def write_split(out, name, rows, mirror, cache_dir, workers):
    by_k, order = {}, []
    for r in rows:
        if r['sample_id'] not in by_k:
            order.append(r['sample_id'])
        by_k.setdefault(r['sample_id'], []).append(r)
    base = (lambda k: k[1:]) if mirror else (lambda k: k)               # mirrored ids carry 'M'; motion from the original
    assert all(k.startswith('M') for k in order) == mirror or not order
    items = [(base(k), [x['clip'] for x in by_k[k]], mirror, str(cache_dir)) for k in order]
    ordered = [r for k in order for r in by_k[k]]
    assert [r['clip_id'] for r in ordered] == [r['clip_id'] for r in rows]

    def feats():
        with Pool(workers) as pool:
            for fs in pool.imap(_work, items, chunksize=4):
                yield from fs
    return C.write_lib_split(out / name, rows, feats())


def pick(rows, n, salt):
    return sorted(rows, key=lambda r: hashlib.sha256((salt + r['clip_id']).encode()).hexdigest())[:n]


def checks(ruler, out, plans, A, a):
    cache = C.SmplCache(a.smpl_cache)
    MIR = C.mirroring()
    res = {}
    allr = {sp: [json.loads(l) for l in open(out / sp / 'clips.jsonl')] for sp in plans}
    offs = {sp: np.load(out / sp / 'offsets.npy') for sp in plans}
    feat = {sp: np.load(out / sp / 'feat141.npy', mmap_mode='r') for sp in plans}
    lens = [r['n_frames'] for sp in allr for r in allr[sp]]
    res['J1 clip length 40-300 and a multiple of 4'] = all(MINF <= L <= MAXF for L in lens) and sum(L % QF != 0 for L in lens) == 0
    ok = all(0 <= r['clip'][0] <= r['clip'][1] < r['T_sample'] for sp in allr for r in allr[sp])
    ok &= all(len(allr[sp]) == len(offs[sp]) and int(offs[sp][-1, 1]) == feat[sp].shape[0] and
              all(int(b - a_) == r['n_frames'] for (a_, b), r in zip(offs[sp], allr[sp])) for sp in allr if allr[sp])
    res['J2 clips inside the sample; offsets consistent with feat141'] = bool(ok)
    d141 = C.data141_index(a.data141)
    j3, j4 = [], []
    for sp in plans:
        mirror = sp == 'mirror_train'
        for r in pick([x for x in allr[sp] if x['clip'][0] > 0], 4, 'j3'):
            m = cache.sample(r['sample_id'][1:] if mirror else r['sample_id'], mirror)
            ref = C.clip_feat(m, *r['clip'])
            i = [x['clip_id'] for x in allr[sp]].index(r['clip_id'])
            a0, b0 = offs[sp][i]
            j3.append(float(np.abs(np.asarray(feat[sp][a0:b0]) - ref).max()))
            if not mirror:
                f, s0, _ = d141[r['sample_id']]
                naive = np.asarray(f[s0 + r['clip'][0]:s0 + r['clip'][1] + 1])
                j4.append(float(np.abs(naive - ref).max()))
    res['J3 sampled stored clips == crop-then-convert recomputed (bitwise)'] = len(j3) >= 4 and max(j3) == 0.0
    res['J4 control: convert-then-crop differs from crop-then-convert (each > 1e-5)'] = len(j4) >= 4 and min(j4) > 1e-5
    j5 = []
    for sp in ('train', 'val', 'test'):
        k = sorted({r['sample_id'] for r in allr[sp]})[0]
        f, s0, e0 = d141[k]
        j5.append(float(np.abs(C.clip_feat(cache.sample(k, False), 0, e0 - s0 - 1) - np.asarray(f[s0:e0])).max()))
    res['J5 whole-sample conversion == data141 (same conversion)'] = max(j5) == 0.0
    perm = MIR.SMPL_JOINTS_FLIP_PERM
    k = sorted(A)[0] if 'mirror_train' not in plans else allr['mirror_train'][0]['sample_id'][1:]
    m0, m1 = cache.sample(k, False), cache.sample(k, True)
    j0 = rt.smpl_forward(m0['global_orient'], m0['body_pose'], C.Z10, m0['transl'])[:, :22]
    j1 = rt.smpl_forward(m1['global_orient'], m1['body_pose'], C.Z10, m1['transl'])[:, :22]
    refl = j0 * np.array([-1.0, 1.0, 1.0])
    e_ok = float(np.abs(j1 - refl[:, perm]).max())
    e_ctrl = float(np.abs(j1 - refl).max())
    res['J6 mirror geometry (permuted < 0.02 m, unpermuted > 0.05 m)'] = e_ok < 0.02 and e_ctrl > 0.05
    cases = {'wave left hand': 'wave right hand', 'Turn right, then turn Left': 'Turn left, then turn Right',
             'rotate clockwise': 'rotate counterclockwise', 'spin counter-clockwise': 'spin clockwise',
             'step leftward': 'step rightward', 'jump up and down': 'jump up and down'}
    res['J7 text left / right and clockwise swap'] = all(C.swap_lr(x) == y for x, y in cases.items()) and \
        C.f_text(['right_arm', 'left_arm'], 'x') == 'left arm, right arm: x'
    if ruler == 'F':
        fx = {'annotations': [{'bodypart': 'left_leg', 'text': 'walk', 'start': 0.0, 'end': 2.0},
                              {'bodypart': 'right_leg', 'text': 'walk', 'start': 0.0, 'end': 2.0},
                              {'bodypart': 'left_arm', 'text': 'walk', 'start': 0.0, 'end': 2.0 + 1 / C.FPS},
                              {'bodypart': 'right_arm', 'text': 'unknown', 'start': 0.0, 'end': 2.0},
                              {'bodypart': 'spine', 'text': 'lean', 'start': 0.0, 'end': 1 / 60}]}
        c, nz = f_candidates(fx, 100)
        res['J8 merge only same window and text (1-frame difference not merged, unknown out, < 1 frame skipped)'] = \
            nz == 1 and sorted(x[2] for x in c) == ['left arm: walk', 'left leg, right leg: walk']
    else:
        res['J8 one clip per event (event index unique per sample)'] = all(
            len({(r['sample_id'], r['event_idx']) for r in allr[sp]}) == len(allr[sp]) for sp in plans)
    ok = all(st['candidates'] == st['n_clips'] + st['nofit'] + st['over300'] for st in plans.values())
    ok &= ruler == 'F' or all(st['zero_len_skipped'] == 0 for st in plans.values())
    base = {sp: {r['sample_id'] for r in allr[sp]} for sp in allr}
    mt = {s[1:] for s in base.get('mirror_train', set())}
    ok &= mt <= base['train'] and all(s.startswith('M') for s in base.get('mirror_train', set()))
    ok &= not (base['train'] & base['val']) and not (base['train'] & base['test']) and not (base['val'] & base['test'])
    ok &= all(s in set(C.adapter_split_ids(a.adapter, sp)) for sp in ('train', 'val', 'test') for s in base[sp])
    res['J9 counts consistent; splits disjoint; mirrored only from train'] = bool(ok)
    j10a, j10b, j10c = [], [], []
    for k in sorted({r['sample_id'] for r in allr['train']})[:2]:
        T = len(cache.sample(k, False)['transl'])
        f_c, f_a = C.clip_feat(cache.sample(k, False), 0, T - 1), C.clip_feat(C.sample_smpl_amass(k, A, False), 0, T - 1)
        g_c, g_a = C.clip_feat(cache.sample(k, True), 0, T - 1), C.clip_feat(C.sample_smpl_amass(k, A, True), 0, T - 1)
        j10a.append(float(np.abs(f_c - f_a).max())); j10b.append(float(np.abs(g_c - g_a).max())); j10c.append(float(np.abs(g_c - f_c).max()))
    res['J10 cache == AMASS read; mirror on cache ~ official-order mirror (< 1e-4); mirror control > 0.05'] = \
        max(j10a) == 0.0 and max(j10b) < 1e-4 and min(j10c) > 0.05
    info = {'J3_maxdiff': j3, 'J4_naive_maxdiff': j4, 'J5_maxdiff': j5, 'J6_mirror_err': e_ok, 'J6_ctrl_err': e_ctrl,
            'J10_cache_vs_amass': j10a, 'J10_mirror_cache_vs_official': j10b, 'J10_mirror_ctrl': j10c}
    return res, info


def main():
    w = paths.work_dir()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--labels', choices=('frankenmotion', 'eventweaver'), required=True)
    ap.add_argument('--adapter', type=Path, default=w / 'adapters/frankenmotion', help='label adapter output (FrankenMotion labels, splits)')
    ap.add_argument('--events-dir', type=Path, default=w / 'events', help='eventweaver: ev_{train,val,test}.jsonl of the extraction')
    ap.add_argument('--export', type=Path, default=w / 'judge_inputs/parser_export.jsonl', help='eventweaver: parser export (local_text)')
    ap.add_argument('--data141', type=Path, default=w / 'data141')
    ap.add_argument('--smpl-cache', type=Path, default=C.root() / 'smpl30_cache')
    ap.add_argument('--out', type=Path, default=None, help='default: $EVENTWEAVER_FM_WORK/rulers/clips_<labels>')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    ruler = C.RULERS[a.labels]
    out = Path(str(a.out or C.lib_dir(ruler)) + ('_smoke' if a.limit else ''))
    if (out / 'BUILD_REPORT.json').exists():
        raise SystemExit(f'{out} is already built; not overwritten')
    C.require_built(a.smpl_cache, 3)
    t0 = time.time()
    A = paths.annotations()
    T = frames_index(a.data141)
    plans, n_frames = {}, {}
    for sp in ('train', 'val', 'test'):
        rows, st = plan(a, ruler, sp, T)
        st['n_clips'] = len(rows)
        plans[sp] = st
        n_frames[sp] = write_split(out, sp, rows, False, a.smpl_cache, a.workers)
        if sp == 'train':
            mrows = []
            for r in rows:
                text, info = mirror_text(ruler, r['local_text'], {k: v for k, v in r.items() if k in ('channels', 'label', 'event_idx', 'verb', 'window_raw')})
                mrows.append({**r, **info, 'clip_id': 'M' + r['clip_id'], 'sample_id': 'M' + r['sample_id'], 'local_text': text, 'mirrored': True})
            plans['mirror_train'] = dict(st)
            n_frames['mirror_train'] = write_split(out, 'mirror_train', mrows, True, a.smpl_cache, a.workers)
        print(f'[{a.labels}] {sp}: {st}  frames={n_frames[sp]}  {time.time() - t0:.0f}s', flush=True)
    res, info = checks(ruler, out, plans, A, a)
    for k, v in res.items():
        print(('PASS ' if v else 'FAIL ') + k, flush=True)
    mir = paths.frankenmotion_root() / 'prepare/amasstools/smpl_mirroring.py'
    rep = {'labels': a.labels, 'limit': a.limit, 'stats': plans, 'frames': n_frames, 'checks': res, 'check_info': info,
           'n_pass': sum(res.values()), 'n_total': len(res),
           'mirror_src_sha256': hashlib.sha256(mir.read_bytes()).hexdigest(), 'elapsed_s': round(time.time() - t0, 1)}
    (out / 'BUILD_REPORT.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"[event_clips {a.labels}] {rep['n_pass']}/{rep['n_total']}", flush=True)
    return 0 if rep['n_pass'] == rep['n_total'] == 10 else 1


if __name__ == '__main__':
    sys.exit(main())
