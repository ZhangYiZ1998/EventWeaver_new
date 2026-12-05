"""AMASS SMPL+H G -> 30 fps SMPL arrays (Y-up), the input of the 141D conversion.

Resampling uses the upstream FrankenMotion functions prepare/amasstools/fix_fps.py::interpolate_fps_poses /
interpolate_fps_trans (target 30 fps instead of 20); Z-up -> Y-up left-multiplies Rx(-90 deg) on translation and root
orientation. Cropping follows the FrankenStein [start, end] seconds with int(seconds x 30) frame indices, before the 141D
conversion (crop, then convert).
"""
from __future__ import annotations

import importlib.util
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from eventweaver.motion import smpl_tools as rt
from experiments.frankenmotion_substitution import paths

FPS = paths.FPS
_FIX = None


def fix_fps():
    """Upstream fix_fps module (imports slerp / loop_amass from its own directory)."""
    global _FIX
    if _FIX is None:
        d = paths.frankenmotion_root() / 'prepare' / 'amasstools'
        if not (d / 'fix_fps.py').is_file():
            raise FileNotFoundError(f'{d}/fix_fps.py not found: run scripts/fetch_frankenmotion.sh or set EVENTWEAVER_FRANKENMOTION_ROOT')
        sys.path.insert(0, str(d))
        spec = importlib.util.spec_from_file_location('frankenmotion_fix_fps', d / 'fix_fps.py')
        _FIX = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_FIX)
    return _FIX


def rotation_zup_to_yup(trans, root_orient):
    Rx = R.from_euler('x', -90, degrees=True).as_matrix()
    trans_new = (Rx @ trans.T).T  # (T, 3)
    # Apply the same frame rotation to the root orientation.
    rot = R.from_rotvec(root_orient)          # Source shape: (T, 3).
    rotmat = rot.as_matrix()                  # Matrix shape: (T, 3, 3).
    rotmat_new = Rx @ rotmat                  # Left-multiply every frame.
    root_orient_new = R.from_matrix(rotmat_new).as_rotvec()  # Restore (T, 3).
    return trans_new, root_orient_new


def amass_to_smpl30(path, zup_to_yup=True):
    FIX = fix_fps()
    d = np.load(paths.amass_dir() / (path + '.npz'))
    old = float(d['mocap_framerate'])
    poses = torch.from_numpy(d['poses']).float()[:, :66]
    trans = torch.from_numpy(d['trans']).float()
    p = FIX.interpolate_fps_poses(poses, old, FPS).numpy().astype(np.float64)
    t = FIX.interpolate_fps_trans(trans, old, FPS).numpy().astype(np.float64)
    root, body = p[:, :3], p[:, 3:66]
    if zup_to_yup:
        t, root = rotation_zup_to_yup(t, root)
    return {'global_orient': root, 'body_pose': body, 'transl': t, 'src_fps': old, 'src_frames': len(d['poses'])}


def crop(m, start, end):
    """[start, end] seconds -> frames b = int(start x 30), e = int(end x 30); an end one frame past the resampled length is
    clamped to the last frame (end_clamped = 1); more than one frame raises."""
    b, e = int(start * FPS), int(end * FPS)
    n = len(m['transl'])
    clamped = 0
    if e > n:
        if e - n > 1:
            raise ValueError(f'crop end {e - n} frames past the sequence (b={b}, e={e}, n={n})')
        e, clamped = n, 1
    assert 0 <= b < e, (b, e, n)
    sl = slice(b, e)
    T = e - b
    return ({'global_orient': m['global_orient'][sl], 'body_pose': m['body_pose'][sl], 'transl': m['transl'][sl],
             'betas': np.zeros((T, 10)), 'n_frames': T}, b, e, clamped)


def canon_reference(m, aux):
    """The input in the canonical frame of the 141D representation (first-frame heading removed, first-frame horizontal
    position at the origin); reference for the round-trip checks."""
    C0 = aux['C'][0]
    Rr = rt.axis_angle_to_matrix(m['global_orient'])
    R_ref = np.einsum('ij,tjk->tik', C0, Rr)
    p = np.einsum('ij,tj->ti', C0, m['transl'] - m['transl'][:1])
    p[:, rt.UP_AXIS] = m['transl'][:, rt.UP_AXIS] - aux['y_floor']
    return R_ref, p
