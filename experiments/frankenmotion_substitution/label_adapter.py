#!/usr/bin/env python3
"""Label adapter: one local-label source in the layout of the official FrankenStein annotations.json, pointing at the
per-sample 141D arrays of build_141d.py, so that the unmodified FrankenMotion TextMotionDataset_Part /
AMASSMotionLoader / TextEmbeddings read it.

--labels frankenmotion   the original FrankenStein part annotations (the paper's caption + FrankenMotion labels arm)
--labels eventweaver     local channels from labels.py (EventWeaver events projected to the eight channels); the
                         sequence_caption entry is the official one, converted exactly as for frankenmotion, so the
                         two label sources differ only in their local annotations

- One 141D array per sample: <out>/motions141/<keyid>.npy (float32; shared by both label sources).
- Times become clip-relative: start = 0, end = frames / 30 (moved to the next float when int(end x 30) would lose a
  frame); annotation boundaries are placed on frame midpoints after resolving the covered frames with the official
  rule (start <= s0 + i/30 < end), so floating-point error cannot move a boundary frame.
- A channel without any event (eventweaver) gets one 'unknown' annotation over the whole clip: the official loader
  requires every body part to be annotated; unknown frames are masked out, so this changes nothing semantically.
- Splits: the official 1-20 s filter on the original annotations decides membership (16,069 of 16,097 samples); the
  adapted clips pass the training configuration's 1.0-20.04 s check (20.04 because float error moves 8 boundaries).
- frankenmotion links the official precomputed text embeddings; eventweaver texts are embedded by text_cache.py.

Checks (all samples, failures must be 0):
  A1 int(end x 30) == frames of the array (the official align() would silently pad / cut otherwise)
  A2 split files = the official filter on the original annotations; every kept sample passes 1.0-20.04 s
  A3 frame labels unchanged: the official TextEmbeddings._format_annotations gives the same (label, frames) sequence
     before and after the conversion (frankenmotion: original absolute times; eventweaver: labels.py clip times)
  A4 every array equals its slice of the 141D build
  A5 (eventweaver) the sequence_caption entries equal those of the frankenmotion adapter
  A6 (eventweaver) the labels cover exactly the samples that enter a split
  A7 every sample in a split has all eight body parts and sequence_caption
usage: python -m experiments.frankenmotion_substitution.label_adapter --labels frankenmotion
       python -m experiments.frankenmotion_substitution.label_adapter --labels eventweaver --compiled <labels.json>
       [--data141 DIR] [--out DIR]   (defaults under $EVENTWEAVER_FM_WORK)
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

from experiments.frankenmotion_substitution import paths

FPS = paths.FPS
EPS = 1e-6                 # end point of the A3 reference grid only
MAX_S = 20.04              # max_seconds of the training configuration (official 20, see above)
MIN_S = 1.0
# = body_part_order of FrankenMotion configs/text_encoder/clip_part.yaml (the official loader needs each one annotated)
BODY_PARTS = ['action', 'trajectory', 'spine', 'head', 'left_arm', 'right_arm', 'left_leg', 'right_leg']
LABEL_SOURCE = {'frankenmotion': 'frankenagent_auto', 'eventweaver': 'eventweaver_auto'}


def official_format_annotations():
    """The official TextEmbeddings._format_annotations (without instantiating the class, so no embeddings are loaded)."""
    root = paths.frankenmotion_root()
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('frankenmotion_text_part', root / 'src/data/text_part.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = mod.TextEmbeddings

    class _Self:
        umin = int(FPS * 0.5)
    _Self._organize_annotations = cls._organize_annotations
    fmt = cls._format_annotations
    return lambda anns, s, e: fmt(_Self(), anns, s, e, FPS)


def load_index(d141):
    rows = {}
    for s in ('train', 'val', 'test'):
        offs = np.load(d141 / s / 'offsets.npy')
        feat = np.load(d141 / s / 'feat141.npy', mmap_mode='r')
        for l in open(d141 / s / 'index.jsonl'):
            m = json.loads(l)
            rows[m['keyid']] = (m, feat, offs)
    return rows


def to_frame_mid(an_list, s0, T, end, k):
    """Covered frames [i0, i1) on the clip grid s0 + i/30 by the official rule; boundaries written at frame midpoints."""
    grid = s0 + np.arange(T) / FPS
    out = []
    for an in an_list:
        inside = np.nonzero((an['start'] <= grid) & (grid < an['end']))[0]
        if len(inside) == 0:
            continue
        i0, i1 = int(inside[0]), int(inside[-1]) + 1
        assert i1 - i0 == len(inside), (k, 'covered frames are not contiguous')
        st = 0.0 if i0 == 0 else (i0 - 0.5) / FPS
        en = end if i1 == T else (i1 - 0.5) / FPS
        out.append({**an, 'start': st, 'end': en})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--labels', required=True, choices=sorted(LABEL_SOURCE))
    ap.add_argument('--compiled', type=Path, default=None, help='eventweaver: output of labels.py')
    ap.add_argument('--data141', type=Path, default=None, help='default: $EVENTWEAVER_FM_WORK/data141')
    ap.add_argument('--out', type=Path, default=None, help='default: $EVENTWEAVER_FM_WORK/adapters')
    ap.add_argument('--out-name', default=None, help='output directory name (default = --labels)')
    a = ap.parse_args()
    if (a.labels == 'eventweaver') != (a.compiled is not None):
        raise SystemExit('--compiled is used with, and only with, --labels eventweaver')
    d141 = a.data141 or paths.work_dir() / 'data141'
    out_root = a.out or paths.work_dir() / 'adapters'
    oname = a.out_name or a.labels
    A = paths.annotations()
    rows = load_index(d141)
    assert set(rows) == set(A), 'the 141D index and the annotations hold different samples'
    fmt = official_format_annotations()
    mdir = out_root / 'motions141'; mdir.mkdir(parents=True, exist_ok=True)
    ann_out = {}
    fails = {'A1': [], 'A2': [], 'A3': [], 'A4': []}
    if a.labels == 'eventweaver':
        X = json.load(open(a.compiled))
        F_ref = json.load(open(out_root / 'frankenmotion/annotations/annotations.json'))
        fails.update({'A5': [], 'A6': []})
    for k in sorted(A):
        v = A[k]; m, feat, offs = rows[k]
        x = np.asarray(feat[offs[m['row']]:offs[m['row'] + 1]])
        T = m['frames']
        f = mdir / f'{k}.npy'
        if not f.exists():
            np.save(f, x.astype(np.float32))
        if not np.array_equal(np.load(f), x):
            fails['A4'].append(k)
        s0 = m['crop_start_f'] / FPS                     # the crop start of the 141D build (b = int(start x 30))
        end = T / FPS
        while int(end * FPS) < T:
            end = float(np.nextafter(end, np.inf))
        if int(end * FPS) != T:
            fails['A1'].append(k)
        if a.labels == 'frankenmotion':
            anns = to_frame_mid(v['annotations'], s0, T, end, k)
        else:
            seqcap = to_frame_mid([an for an in v['annotations'] if an['bodypart'] == 'sequence_caption'], s0, T, end, k)
            src_local = [an for an in X.get(k, {}).get('annotations', []) if an['bodypart'] != 'sequence_caption']
            local = to_frame_mid(src_local, 0.0, T, end, k)
            anns = seqcap + local
            ref_sc = [an for an in F_ref[k]['annotations'] if an['bodypart'] == 'sequence_caption']
            if seqcap != ref_sc:
                fails['A5'].append(k)
            if fmt(src_local, 0.0, T / FPS + EPS) != fmt(local, 0.0, end):
                fails['A3'].append(k)
            have = {an['bodypart'] for an in local}
            anns += [{'text': 'unknown', 'start': 0.0, 'end': end, 'bodypart': p, 'fill': 'no_event_in_channel'}
                     for p in BODY_PARTS if p not in have]
        nv = {**v, 'path': k, 'start': 0.0, 'end': end, 'duration': end, 'annotations': anns,
              'label_source': LABEL_SOURCE[a.labels], 'source_path': v['path'], 'source_start_s': s0}
        ann_out[k] = nv
        keep_old = 1.0 <= v['end'] - v['start'] <= 20.0 and 'humanact12' not in v['path']
        nv['official_filter_kept'] = bool(keep_old)
        if keep_old and not (MIN_S <= nv['end'] - nv['start'] <= MAX_S):
            fails['A2'].append(k)
        if a.labels == 'frankenmotion':
            old = fmt(v['annotations'], s0, s0 + T / FPS + EPS)
            new = fmt(anns, 0.0, end)
            if old != new:
                fails['A3'].append(k)
    ddir = out_root / oname / 'annotations'; ddir.mkdir(parents=True, exist_ok=True)
    (ddir / 'annotations.json').write_text(json.dumps(ann_out, ensure_ascii=False))
    sp = ddir / 'splits'; sp.mkdir(exist_ok=True)
    excluded = []
    for s in ('train', 'val', 'test'):
        ids = paths.split_ids(s)
        keep = [i for i in ids if ann_out[i]['official_filter_kept']]
        excluded += [i for i in ids if not ann_out[i]['official_filter_kept']]
        (sp / f'{s}.txt').write_text('\n'.join(keep) + '\n')
    in_splits = {l.strip() for s in ('train', 'val', 'test') for l in open(sp / f'{s}.txt') if l.strip()}
    fails['A7'] = [k for k in sorted(in_splits)
                   if not set(BODY_PARTS + ['sequence_caption']) <= {an['bodypart'] for an in ann_out[k]['annotations']}]
    if a.labels == 'eventweaver':
        fails['A6'] = sorted(in_splits - set(X)) + sorted(set(X) - in_splits)
    if in_splits != {k for k, v in ann_out.items() if v['official_filter_kept']}:
        fails['A2'].append('split_membership')
    if a.labels == 'frankenmotion':
        te = out_root / oname / 'text_embeddings'
        if not te.exists():
            os.symlink(paths.frankenstein_dir() / 'text_embeddings', te)
    rep = {'labels': a.labels, 'out_name': oname, 'compiled': str(a.compiled) if a.compiled else None, 'n_samples': len(ann_out),
           'fails': {k: len(v) for k, v in fails.items()}, 'fail_examples': {k: v[:10] for k, v in fails.items()},
           'eps_s': EPS, 'fps': FPS, 'n_motion_files': sum(1 for _ in mdir.glob('*.npy')), 'n_in_splits': len(in_splits),
           'excluded_by_official_filter': excluded,
           'config_note': f'the training configuration sets data.min_seconds={MIN_S}, data.max_seconds={MAX_S} (official 20); the split files decide the sample set'}
    rep['all_ok'] = all(v == 0 for v in rep['fails'].values()) and rep['n_motion_files'] == len(ann_out)
    (out_root / oname / 'ADAPTER_REPORT.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: rep[k] for k in ('labels', 'n_samples', 'n_in_splits', 'fails', 'all_ok')}, ensure_ascii=False))
    return 0 if rep['all_ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
