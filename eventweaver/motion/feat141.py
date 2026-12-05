"""Judge input (motion16 arrays) -> 141D representation.

All formulas call `motion/repr141.py::to_141d` and the rotation helpers in `smpl_tools`; nothing is reimplemented.
Interface: Y up, Z forward; 6D = the first two **rows** of the rotation matrix (as in 141D); 30 fps; joints 1-21 =
SMPL body_pose (parent-local), joint 0 = global_orient; channels 0:3 = joint world positions.
- Translation uses the pelvis joint position: in SMPL, pelvis position = transl + a constant (the root rotates about
  the pelvis), so the planar velocity is value-for-value the same as with transl;
  height = pelvis y - y_floor, which differs from transl_y - y_floor by a constant (the rest pelvis height) that
  cancels after normalisation. **Channel [140] of this 141D therefore must not be mixed with 141D computed from SMPL
  translation height.**
- y_floor = the minimum y over the 22 joints of the whole sequence (forward kinematics first, then joints).
- The Judge does not crop (whole sequences are read), so one conversion per sequence suffices; any future cropping
  must crop before converting.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

from eventweaver.motion import smpl_tools as rt   # noqa: E402

from eventweaver.motion import repr141 as R141

DIM = R141.DIM
# mirror: M = diag(-1,1,1), R' = M R M; per-component signs of the "first two rows" 6D (same as factory.MIRROR_SIGN_ROT6D['data'])
MIRROR_SIGN_6D = np.array([1., -1., -1., -1., 1., 1.])
# SMPL left/right joint pairs (joint ids); body_pose index = joint id - 1
LR_PAIRS = [(1, 2), (4, 5), (7, 8), (10, 11), (13, 14), (16, 17), (18, 19), (20, 21)]


def motion16_to_141d(m):
    """m: [T, J>=22, C>=12] (motion16 or motion18) -> float32 [T, 141]."""
    m = np.asarray(m, dtype=np.float64)
    if m.ndim != 3 or m.shape[1] < 22 or m.shape[2] < 12:
        raise ValueError(f'expected (T, >=22, >=12), got {m.shape}')
    m = m[:, :22]
    T = m.shape[0]
    R = rt.rot6d_to_matrix(m[:, :, 6:12])                       # (T,22,3,3)
    aa = rt.matrix_to_axis_angle(R)                             # (T,22,3)
    arrays = {'n_frames': T, 'global_orient': aa[:, 0], 'body_pose': aa[:, 1:].reshape(T, 63), 'transl': m[:, 0, 0:3]}
    return R141.to_141d(arrays, floor=float(m[:, :, rt.UP_AXIS].min()))


def mirror_141d(f):
    """Left/right mirror of 141D (R' = M R M, M = diag(-1,1,1)): left and right joints of the body block are swapped and
    multiplied by the 6D signs; delta heading and the heading-free root rotation are multiplied by the 6D signs; the
    lateral planar velocity is negated; the height is unchanged."""
    f = np.asarray(f, dtype=np.float64)
    T = f.shape[0]
    body = f[:, R141.S_BODY].reshape(T, 21, 6).copy()
    perm = list(range(21))
    for a, b in LR_PAIRS:
        perm[a - 1], perm[b - 1] = b - 1, a - 1
    body = body[:, perm] * MIRROR_SIGN_6D
    out = f.copy()
    out[:, R141.S_BODY] = body.reshape(T, 126)
    out[:, R141.S_DHEAD] = f[:, R141.S_DHEAD] * MIRROR_SIGN_6D
    out[:, R141.S_TILT] = f[:, R141.S_TILT] * MIRROR_SIGN_6D
    out[:, R141.S_VEL] = f[:, R141.S_VEL] * np.array([-1., 1.])
    return out.astype(np.float32)
