#!/usr/bin/env python3
"""Cut event clips out of whole-sequence 141-D features (GT or generated), with the same result convention as "cut motion16, then motion16_to_141d".

Only three parts of the 141-D layout (eventweaver/motion/repr141.py) depend on the clip start / the whole sequence:
* [126:132] delta heading: the first clip frame must be I (delta C_0 = I);
* [138:140] planar velocity: the first clip frame must be 0 (v_0 = 0);
* [140] root height = pelvis y - floor, floor = minimum y of the 22 joints within the clip. 141-D holds no joint positions => SMPL FK gives "joint height relative to the pelvis":
  the height does not depend on the heading around the vertical axis, so only the de-headed root rotation [132:138] + body rotations [0:126] are needed; translation 0, betas 0 (neutral body).
  The foot-joint height of the neutral body differs from the motion16 skeleton by an approximately constant offset (median 1.9 cm measured) => **FK is used for the change of the floor only, not its absolute value**:
  delta_floor = min_{t in clip, j}(h_t + dy_tj) - min_{t in sequence, j}(h_t + dy_tj); new clip height = h - delta_floor.
  The whole sequence's floor is aligned by definition (lowest point = 0), and the body-shape offset cancels in the difference; when the window contains the lowest frame of the sequence, delta_floor = 0 and the result equals a direct cut value by value (a direct cut is correct then).
All other channels are cut directly.

"""
from __future__ import annotations

import argparse, importlib.util, json, sys
from pathlib import Path

import numpy as np

from eventweaver.motion import smpl_tools as rt
from eventweaver.motion import repr141 as R141
ID6 = rt.matrix_to_rot6d(np.eye(3)[None]).reshape(6)
_M = None


def rel_joint_height(f141: np.ndarray) -> np.ndarray:
    """[T,141] -> heights of the 22 joints relative to the pelvis [T,22] (neutral SMPL FK, without heading and translation)."""
    global _M
    _M = _M or rt.load_smpl_model()
    T = f141.shape[0]
    tilt = rt.rot6d_to_matrix(np.asarray(f141[:, R141.S_TILT], np.float64))
    body = rt.rot6d_to_matrix(np.asarray(f141[:, R141.S_BODY], np.float64).reshape(T * 21, 6)).reshape(T, 21, 3, 3)
    j = rt.smpl_forward(rt.matrix_to_axis_angle(tilt), rt.matrix_to_axis_angle(body).reshape(T, 63), np.zeros(10), np.zeros((T, 3)), model=_M)
    y = np.asarray(j)[:, :22, rt.UP_AXIS]
    return y - y[:, :1]


def crop141(full: np.ndarray, s: int, e: int, rel_y: np.ndarray | None = None) -> np.ndarray:
    """Frame interval [s,e) of a whole-sequence 141-D [T,141] -> clip 141-D (float32). rel_y = rel_joint_height of the whole sequence (pass it when cutting several windows from one sequence, to avoid repeating FK)."""
    if not 0 <= s < e <= full.shape[0]:
        raise ValueError(f'invalid interval [{s},{e}), T={full.shape[0]}')
    ry = rel_joint_height(np.asarray(full)) if rel_y is None else np.asarray(rel_y, np.float64)
    if ry.shape[0] != full.shape[0]:
        raise ValueError('rel_y must be that of the whole sequence')
    low = (np.asarray(full[:, R141.I_HEIGHT], np.float64)[:, None] + ry).min(1)            # lowest joint per frame (relative to the sequence floor, FK convention)
    c = np.array(full[s:e], dtype=np.float64)
    c[0, R141.S_DHEAD] = ID6
    c[0, R141.S_VEL] = 0.0
    c[:, R141.I_HEIGHT] -= low[s:e].min() - low.min()                                       # Δfloor
    return c.astype(np.float32)
