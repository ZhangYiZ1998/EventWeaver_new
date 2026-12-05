"""Body-frame helpers of the paper's event rendering code, as used by event-level TMR scoring: UP, across, facing."""

from __future__ import annotations
import numpy as np


UP = np.array([0.0, 1.0, 0.0])


def across(p: np.ndarray) -> np.ndarray:
    """Per-frame person's-own-left vector from hips + shoulders (SMPL-left minus SMPL-right), 3D, unit."""
    L = (p[:, 1] - p[:, 2]) + (p[:, 16] - p[:, 17])
    n = np.linalg.norm(L, axis=1, keepdims=True)
    assert (n > 1e-6).all(), 'degenerate hip/shoulder vectors'
    return L / n


def facing(p: np.ndarray) -> np.ndarray:
    """Per-frame horizontal facing (= horizontal(left) x up), unit. Robust for lying/sitting poses,
    unlike the toe direction (2026-10-08: toe-based yaw mis-oriented 86/6794 test clips, mostly
    stand_up / stand / lay / sit)."""
    L = across(p).copy(); L[:, 1] = 0.0
    f = np.cross(L, UP)
    n = np.linalg.norm(f, axis=1, keepdims=True)
    assert (n > 1e-6).all(), 'degenerate horizontal across vector'
    return f / n
