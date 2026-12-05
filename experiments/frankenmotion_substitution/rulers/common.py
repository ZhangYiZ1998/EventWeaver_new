"""Shared pieces of the ruler libraries: locations, left/right text swap, sample-level SMPL from the cache, mirroring
(official FrankenMotion flip_pose), crop-then-convert to 141-D.

Locations (all under $EVENTWEAVER_FM_WORK/rulers unless given on the command line):
  smpl30_cache/            sample-level 30 fps Y-up SMPL parameters (smpl_cache.py)
  clips_frankenmotion/     event clip library from the FrankenMotion local labels   (event_clips.py --labels frankenmotion)
  clips_eventweaver/       event clip library from the EventWeaver events            (event_clips.py --labels eventweaver)
  sequences/               whole-sequence library, caption_label                    (seq_lib.py)
  normalizer/              141-D normalisation of the three rulers                  (normalizer.py)
  texts.txt, text_cache/   texts of the three libraries and their TMR text cache    (texts.py, scripts/build_text_cache.py)
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import torch

from eventweaver.motion import repr141 as R141
from eventweaver.motion import smpl_tools as rt
from experiments.frankenmotion_substitution import motion as M
from experiments.frankenmotion_substitution import paths

FPS = paths.FPS
Z10 = np.zeros(10)
CHANNELS = ['action', 'trajectory', 'spine', 'head', 'left_arm', 'right_arm', 'left_leg', 'right_leg']   # = labels.CHANNELS
CH_NAME = {c: c.replace('_', ' ') for c in CHANNELS}
CH_MIRROR = {'left_arm': 'right_arm', 'right_arm': 'left_arm', 'left_leg': 'right_leg', 'right_leg': 'left_leg'}
RULERS = {'frankenmotion': 'F', 'eventweaver': 'E', 'sequence': 'S'}
LIB_NAME = {'F': 'clips_frankenmotion', 'E': 'clips_eventweaver', 'S': 'sequences'}
MAX_FRAMES = {'F': 300, 'E': 300, 'S': 601}


def root() -> Path:
    return paths.work_dir() / 'rulers'


def lib_dir(ruler: str) -> Path:
    return root() / LIB_NAME[ruler]


# ---------------- text left / right swap (mirroring) ----------------
_SWAP = {'left': 'right', 'right': 'left', 'leftward': 'rightward', 'rightward': 'leftward', 'leftwards': 'rightwards',
         'rightwards': 'leftwards', 'clockwise': 'counterclockwise', 'counterclockwise': 'clockwise',
         'counter-clockwise': 'clockwise', 'anticlockwise': 'clockwise', 'anti-clockwise': 'clockwise'}
SWAP_RE = re.compile(r'\b(' + '|'.join(sorted(map(re.escape, _SWAP), key=len, reverse=True)) + r')\b', re.IGNORECASE)


def swap_lr(text):
    def rep(m):
        w = m.group(0)
        out = _SWAP[w.lower()]
        return out.capitalize() if w[0].isupper() else out
    return SWAP_RE.sub(rep, text)


def f_text(channels, label):
    """FrankenMotion clip text: channel names (fixed order) + ': ' + the label."""
    return ', '.join(CH_NAME[c] for c in sorted(channels, key=CHANNELS.index)) + ': ' + label


# ---------------- inputs ----------------
def adapter_split_ids(adapter: Path, split: str):
    return [l.strip() for l in open(adapter / f'annotations/splits/{split}.txt') if l.strip()]


def data141_index(d141: Path):
    """keyid -> (feat141 memmap, start, end) over the three splits (offsets are 1-D cumulative, N + 1)."""
    out = {}
    for s in ('train', 'val', 'test'):
        idx = [json.loads(l) for l in open(d141 / s / 'index.jsonl')]
        off = np.load(d141 / s / 'offsets.npy')
        f = np.load(d141 / s / 'feat141.npy', mmap_mode='r')
        assert off.ndim == 1 and len(off) == len(idx) + 1, (s, off.shape, len(idx))
        for m, a, b in zip(idx, off[:-1], off[1:]):
            out[m['keyid']] = (f, int(a), int(b))
    return out


_MIR = None


def mirroring():
    """Official FrankenMotion prepare/amasstools/smpl_mirroring.py (flip_pose, SMPL_JOINTS_FLIP_PERM)."""
    global _MIR
    if _MIR is None:
        M.fix_fps()                                   # puts prepare/amasstools on sys.path (smpl_mirroring imports loop_amass)
        p = paths.frankenmotion_root() / 'prepare/amasstools/smpl_mirroring.py'
        spec = importlib.util.spec_from_file_location('frankenmotion_smpl_mirroring', p)
        _MIR = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_MIR)
    return _MIR


# ---------------- motion: crop, then convert ----------------
def smpl30(path, mirror):
    """= motion.amass_to_smpl30; with mirror, the official flip_pose + negated x translation after resampling and before
    Z-up -> Y-up (the official order). Used only as the reference of check J10."""
    FIX, MIR = M.fix_fps(), mirroring()
    d = np.load(paths.amass_dir() / (path + '.npz'))
    old = float(d['mocap_framerate'])
    poses = torch.from_numpy(d['poses']).float()[:, :66]
    trans = torch.from_numpy(d['trans']).float()
    p = FIX.interpolate_fps_poses(poses, old, FPS)
    t = FIX.interpolate_fps_trans(trans, old, FPS)
    if mirror:
        p = MIR.flip_pose(p)
        x, y, z = torch.unbind(t, dim=-1)
        t = torch.stack((-x, y, z), axis=-1)
    p, t = p.numpy().astype(np.float64), t.numpy().astype(np.float64)
    root_, body = p[:, :3], p[:, 3:66]
    t, root_ = M.rotation_zup_to_yup(t, root_)
    return {'global_orient': root_, 'body_pose': body, 'transl': t}


def sample_smpl_amass(k, A, mirror):
    m, b, e, _ = M.crop(smpl30(A[k]['path'], mirror), A[k]['start'], A[k]['end'])
    return m


class SmplCache:
    """smpl30_cache/ (smpl_cache.py): crop of every sample, 30 fps, Y-up, global_orient 3 + body_pose 63 + transl 3."""

    def __init__(self, d: Path):
        rep = json.loads((d / 'BUILD_REPORT.json').read_text())
        assert rep['n_pass'] == rep['n_total'] == 3, rep['checks']
        ks = [json.loads(l)['keyid'] for l in open(d / 'index.jsonl')]
        self.pos = {k: i for i, k in enumerate(ks)}
        self.off = np.load(d / 'offsets.npy')
        self.arr = np.load(d / 'smpl69.npy', mmap_mode='r')

    def sample(self, k, mirror):
        """Mirroring here acts on the Y-up parameters: the official flip_pose (joint left / right swap, axis-angle y / z
        negated) + negated x translation; mirroring in x commutes with the rotation about x of Z-up -> Y-up, so this equals
        the official mirror-before-rotation order (check J10 against a fresh AMASS read)."""
        i = self.pos[k]
        x = np.array(self.arr[self.off[i]:self.off[i + 1]], dtype=np.float64)
        T = len(x)
        if mirror:
            p = mirroring().flip_pose(torch.from_numpy(np.ascontiguousarray(x[:, :66]))).numpy()
            x = np.concatenate([p, x[:, 66:69] * np.array([-1.0, 1.0, 1.0])], axis=1)
        return {'global_orient': x[:, :3], 'body_pose': x[:, 3:66], 'transl': x[:, 66:69], 'betas': np.zeros((T, 10)), 'n_frames': T}


def clip_feat(m, s, e):
    """Clip [s, e] (closed) cropped, then converted; floor = lowest of the 22 joints inside the clip (as build_141d)."""
    sl = slice(s, e + 1)
    c = {'global_orient': m['global_orient'][sl], 'body_pose': m['body_pose'][sl], 'transl': m['transl'][sl],
         'betas': np.zeros((e + 1 - s, 10)), 'n_frames': e + 1 - s}
    j = rt.smpl_forward(c['global_orient'], c['body_pose'], Z10, c['transl'])
    return R141.to_141d(c, floor=float(j[:, :22, rt.UP_AXIS].min())).astype(np.float32)


def write_lib_split(d: Path, rows, feats):
    """<d>/{clips.jsonl, offsets.npy (N, 2) [start, end), feat141.npy float32}; feats yields one array per row."""
    d.mkdir(parents=True, exist_ok=True)
    n = sum(r['n_frames'] for r in rows)
    feat = np.lib.format.open_memmap(d / 'feat141.npy', mode='w+', dtype=np.float32, shape=(n, 141))
    offs = np.zeros((len(rows), 2), dtype=np.int64)
    pos = 0
    for i, (r, f) in enumerate(zip(rows, feats)):
        assert f.shape == (r['n_frames'], 141) and np.isfinite(f).all(), (r['clip_id'], f.shape)
        feat[pos:pos + len(f)] = f
        offs[i] = (pos, pos + len(f))
        pos += len(f)
    assert pos == n
    feat.flush()
    del feat
    np.save(d / 'offsets.npy', offs)
    with open(d / 'clips.jsonl', 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    return n


def require_built(d: Path, n_checks: int):
    rep = json.loads((d / 'BUILD_REPORT.json').read_text())
    if not rep['n_pass'] == rep['n_total'] == n_checks:
        raise SystemExit(f"refused: {d} has {rep['n_pass']}/{rep['n_total']} build checks passing")
    return rep
