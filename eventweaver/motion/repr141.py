#!/usr/bin/env python
"""141D canonical motion representation (Eq. 3 of the paper) -- forward and inverse transforms.

    141 = 126 (parent-local 6D of the 21 non-root joints)
        +   6 (delta heading)
        +   6 (heading-free root rotation)
        +   2 (heading-local root XZ velocity)
        +   1 (floor-relative root height)

Conventions:
  * world frame Y-up / Z-forward, right-handed; lengths in metres, velocities in m/frame, canonical fps = 30.
  * 6D always follows the PyTorch3D family: the **first two rows** of the rotation matrix, laid out as [a1,a2];
    `smpl_tools.matrix_to_rot6d` / `rot6d_to_matrix` are reused rather than reimplemented.
  * heading removal angle c_t = -atan2(R_t[0,2], R_t[2,2]), C_t = R_y(c_t) (the **removal** rotation).
  * no up-vector fallback: a degeneracy audit over the whole dataset found a single frame with rho < 1e-4.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from eventweaver.motion import smpl_tools as rt

D_BODY, D_DH, D_TILT, D_VEL, D_H = 126, 6, 6, 2, 1
DIM = D_BODY + D_DH + D_TILT + D_VEL + D_H          # 141
S_BODY = slice(0, 126)
S_DHEAD = slice(126, 132)
S_TILT = slice(132, 138)
S_VEL = slice(138, 140)
I_HEIGHT = 140
N_BODY_JOINTS = 22                                   # root + 21, as in the 141D convention


# --------------------------------------------------------------------- basics
def _ry(angle: np.ndarray) -> np.ndarray:
    """Rotation about the world Y axis, (...,) -> (...,3,3)."""
    a = np.asarray(angle, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([np.stack([c, z, s], -1),
                     np.stack([z, o, z], -1),
                     np.stack([-s, z, c], -1)], axis=-2)


def heading_removal_angle(R: np.ndarray) -> np.ndarray:
    """c_t = -atan2(R[0,2], R[2,2]). R: (...,3,3) -> (...,)"""
    R = np.asarray(R, dtype=np.float64)
    return -np.arctan2(R[..., 0, 2], R[..., 2, 2])


def heading_rho(R: np.ndarray) -> np.ndarray:
    """Degeneracy measure rho = sqrt(R[0,2]^2 + R[2,2]^2); the closer to 0, the worse conditioned."""
    R = np.asarray(R, dtype=np.float64)
    return np.sqrt(R[..., 0, 2] ** 2 + R[..., 2, 2] ** 2)


def floor_height(joints: np.ndarray) -> float:
    """y_floor = min_{t,j} p[t,j,y] over the 22 body joints (hands excluded)."""
    p = np.asarray(joints, dtype=np.float64)[:, :N_BODY_JOINTS, :]
    return float(p[:, :, rt.UP_AXIS].min())


# --------------------------------------------------------------------- forward transform
def to_141d(sample_or_arrays, floor: float | str = "fk", model: dict | None = None,
            return_aux: bool = False):
    """SMPL -> 141D.

    Args:
        sample_or_arrays: a sample dict or the result of smpl_tools.motion_arrays.
        floor: `"fk"` computes y_floor per sequence with SMPL forward kinematics (default, slow);
               a float is used directly as y_floor (fast; only where that has been shown to be valid).
        return_aux: also return {c, C, rho, y_floor} for auditing / reconstruction.

    Returns:
        float32 (T,141); with return_aux, (feat, aux).
    """
    m = (rt.motion_arrays(sample_or_arrays)
         if "smpl_transl" in sample_or_arrays else sample_or_arrays)
    T = int(m["n_frames"])
    if T < 1:
        raise rt.ToolError("empty sequence, cannot convert to 141D")

    body_aa = np.asarray(m["body_pose"], dtype=np.float64).reshape(T, 21, 3)
    root_aa = np.asarray(m["global_orient"], dtype=np.float64).reshape(T, 3)
    p = np.asarray(m["transl"], dtype=np.float64).reshape(T, 3)

    R = rt.axis_angle_to_matrix(root_aa)                       # (T,3,3) root world rotation
    c = heading_removal_angle(R)                               # (T,)
    C = _ry(c)                                                 # (T,3,3) removal rotation

    feat = np.empty((T, DIM), dtype=np.float64)

    # [0:126] parent-local 6D of the 21 non-root joints
    feat[:, S_BODY] = rt.matrix_to_rot6d(rt.axis_angle_to_matrix(body_aa)).reshape(T, D_BODY)

    # [126:132] delta heading: dC_0 = I, dC_t = R_y(c_t - c_{t-1})
    dc = np.zeros(T, dtype=np.float64)
    if T > 1:
        # wrap the angle difference to (-pi,pi] with atan2(sin,cos) to avoid fake huge turns at +-pi
        d = c[1:] - c[:-1]
        dc[1:] = np.arctan2(np.sin(d), np.cos(d))
    feat[:, S_DHEAD] = rt.matrix_to_rot6d(_ry(dc))

    # [132:138] heading-free root rotation: R~_t = C_t · R_t
    feat[:, S_TILT] = rt.matrix_to_rot6d(C @ R)

    # [138:140] heading-local planar velocity: v_0 = 0, v_t = [C_{t-1}(p_t - p_{t-1})]_xz
    v = np.zeros((T, 3), dtype=np.float64)
    if T > 1:
        v[1:] = np.einsum("tij,tj->ti", C[:-1], p[1:] - p[:-1])
    feat[:, S_VEL] = v[:, [0, 2]]

    # [140] floor-relative root height
    if isinstance(floor, str):
        if floor != "fk":
            raise rt.UsageError(f"floor must be 'fk' or a float, got {floor!r}")
        y_floor = floor_height(np.asarray(rt.smpl_joints(m, model=model)))
    else:
        y_floor = float(floor)
    feat[:, I_HEIGHT] = p[:, rt.UP_AXIS] - y_floor

    out = feat.astype(np.float32)
    if return_aux:
        return out, {"c": c, "C": C, "rho": heading_rho(R), "y_floor": y_floor}
    return out


# --------------------------------------------------------------------- inverse transform
def from_141d(feat: np.ndarray, y_floor: float = 0.0) -> dict:
    """141D -> canonical SMPL (rotation matrices + translation).

    Canonical reconstruction: C_0 = I (the first frame faces +Z), x_0 = z_0 = 0;
    the height comes directly from channel [140], without integration.

    Returns:
        {"root_rotmat": (T,3,3), "body_rotmat": (T,21,3,3), "transl": (T,3), "c": (T,)}
    """
    f = np.asarray(feat, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] != DIM:
        raise rt.UsageError(f"expected (T,{DIM}), got {f.shape}")
    T = f.shape[0]

    body = rt.rot6d_to_matrix(f[:, S_BODY].reshape(T * 21, 6)).reshape(T, 21, 3, 3)

    # C_t = dC_t · C_{t-1}; dC is a pure rotation about Y, so accumulating the angle is more stable
    dC = rt.rot6d_to_matrix(f[:, S_DHEAD])
    dc = np.arctan2(dC[:, 0, 2], dC[:, 2, 2])          # recover a from R_y(a)
    c = np.cumsum(dc)                                   # c_0 = dc_0 = 0 -> C_0 = I
    C = _ry(c)

    tilde = rt.rot6d_to_matrix(f[:, S_TILT])
    root = np.einsum("tji,tjk->tik", C, tilde)          # R_t = C_t^T · R~_t

    # dp_t = C_{t-1}^T · [v_x, 0, v_z]^T, accumulated per frame; the first frame starts at the horizontal origin
    v3 = np.zeros((T, 3), dtype=np.float64)
    v3[:, 0], v3[:, 2] = f[:, S_VEL][:, 0], f[:, S_VEL][:, 1]
    dp = np.zeros((T, 3), dtype=np.float64)
    if T > 1:
        dp[1:] = np.einsum("tji,tj->ti", C[:-1], v3[1:])
    p = np.cumsum(dp, axis=0)
    p[:, rt.UP_AXIS] = f[:, I_HEIGHT] + y_floor         # height overwritten directly

    return {"root_rotmat": root, "body_rotmat": body, "transl": p.astype(np.float32), "c": c}
