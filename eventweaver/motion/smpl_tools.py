"""Rotation and SMPL helpers used by EventWeaver.

Extracted verbatim (function bodies unchanged) from the authors' SMPL toolkit.
Only path defaults were changed: the SMPL model location comes from eventweaver.paths.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from eventweaver import paths as _paths


UP_AXIS = 1


DEFAULT_SMPL_MODEL_DIR = os.environ.get(
    "EVENTWEAVER_SMPL_DIR",
    str(_paths.smpl_dir()),
)


def motion_arrays(sample: dict) -> dict:
    """Take the four motion arrays (float32) out of a sample dict and check their shapes."""
    go = np.asarray(sample["smpl_global_orient"], dtype=np.float32)
    bp = np.asarray(sample["smpl_body_pose"], dtype=np.float32)
    be = np.asarray(sample["smpl_betas"], dtype=np.float32)
    tr = np.asarray(sample["smpl_transl"], dtype=np.float32)
    T = go.shape[0]
    assert bp.shape == (T, 63) and tr.shape == (T, 3) and go.shape == (T, 3), \
        f"unexpected shapes: go{go.shape} bp{bp.shape} tr{tr.shape}"
    assert be.shape[0] == T, f"betas frame count differs: {be.shape}"
    return {"global_orient": go, "body_pose": bp, "betas": be, "transl": tr, "n_frames": T}


def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Axis-angle (...,3) -> rotation matrix (...,3,3), Rodrigues formula, batched numpy."""
    aa = np.asarray(aa, dtype=np.float64)
    shape = aa.shape[:-1]
    v = aa.reshape(-1, 3)
    th = np.linalg.norm(v, axis=1, keepdims=True)
    k = np.divide(v, th, out=np.zeros_like(v), where=th > 1e-8)
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
    K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    R = np.eye(3)[None] + s * K + (1 - c) * (K @ K)
    return R.reshape(*shape, 3, 3)


def matrix_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Rotation matrix (...,3,3) -> axis-angle (...,3) (via quaternions, numerically stable)."""
    R = np.asarray(R, dtype=np.float64)
    shape = R.shape[:-2]
    M = R.reshape(-1, 3, 3)
    tr = np.trace(M, axis1=1, axis2=2)
    cos = np.clip((tr - 1) / 2, -1, 1)
    th = np.arccos(cos)
    vec = np.stack([M[:, 2, 1] - M[:, 1, 2], M[:, 0, 2] - M[:, 2, 0], M[:, 1, 0] - M[:, 0, 1]], -1)
    s = np.sin(th)
    out = np.zeros_like(vec)
    reg = s > 1e-6
    out[reg] = vec[reg] / (2 * s[reg, None]) * th[reg, None]
    # theta ~ pi: take the axis from the largest column of R+I
    near_pi = (~reg) & (th > 1e-3)
    if near_pi.any():
        A = M[near_pi] + np.eye(3)
        col = np.argmax(np.linalg.norm(A, axis=1), axis=1)
        ax = A[np.arange(len(A)), :, col]
        ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
        out[near_pi] = ax * th[near_pi, None]
    return out.reshape(*shape, 3)


_SMPL_MODEL: dict | None = None


SMPL_ASSET_NPZ = _paths.smpl_dir() / "smpl_neutral.npz"   # converted SMPL neutral model in the user's SMPL directory


def _find_smpl_file() -> Path:
    cand = []
    env_file = os.environ.get("EVENTWEAVER_SMPL_MODEL")
    if env_file:
        cand.append(Path(env_file))
    cand.append(SMPL_ASSET_NPZ)
    base = Path(DEFAULT_SMPL_MODEL_DIR)
    for sub in ("smpl", "."):
        for name in ("SMPL_NEUTRAL.npz", "SMPL_NEUTRAL.pkl", "SMPL_NEUTRAL.PKL"):
            cand.append(base / sub / name)
    for p in cand:
        if p.exists():
            return p
    raise FileNotFoundError(
        "SMPL neutral model not found. Set EVENTWEAVER_SMPL_MODEL to SMPL_NEUTRAL.pkl/.npz, "
        "or EVENTWEAVER_SMPL_DIR to a directory containing smpl/SMPL_NEUTRAL.pkl (see docs/DATA.md).\n"
        f"Tried: {[str(c) for c in cand]}")


class _ChumpyStub:
    """Placeholder class: shapedirs in the official SMPL pkl is a chumpy object; chumpy is bypassed and the underlying array taken directly."""

    def __setstate__(self, state):
        self._state = state

    def to_numpy(self):
        st = getattr(self, "_state", {})
        return np.asarray(st["x"]) if isinstance(st, dict) and "x" in st else None


class _NoChumpyUnpickler:
    @staticmethod
    def load(path: Path):
        import pickle

        class U(pickle.Unpickler):
            def find_class(self, module, name):
                if module.startswith("chumpy"):
                    return _ChumpyStub
                return super().find_class(module, name)

        with open(path, "rb") as f:
            return U(f, encoding="latin1").load()


def _to_dense(x):
    if x is None:
        return None
    if isinstance(x, _ChumpyStub):
        x = x.to_numpy()
    if hasattr(x, "toarray"):  # scipy sparse matrix
        x = x.toarray()
    return np.asarray(x, dtype=np.float64)


def load_smpl_model(path: str | Path | None = None, cache: bool = True) -> dict:
    """Load the SMPL neutral model as a plain numpy dict (no chumpy / torch / smplx needed).

    Supports the official .pkl (its chumpy objects are bypassed) and .npz. After the first read from pkl it is cached
    as smpl_neutral.npz in the SMPL directory (eventweaver.paths.smpl_dir()), after which loading takes about 0.1 s.
    Returns v_template / shapedirs / posedirs / J_regressor / weights / parents / faces.
    """
    global _SMPL_MODEL
    if _SMPL_MODEL is not None and path is None:
        return _SMPL_MODEL
    p = Path(path) if path else _find_smpl_file()
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        M = {k: z[k] for k in z.files}
        M["parents"] = M["parents"].astype(np.int64)
    else:
        d = _NoChumpyUnpickler.load(p)
        kin = np.asarray(d["kintree_table"])
        parents = kin[0].astype(np.int64).copy()
        parents[0] = -1
        M = {"v_template": _to_dense(d["v_template"]),
             "shapedirs": _to_dense(d["shapedirs"]),
             "posedirs": _to_dense(d["posedirs"]),
             "J_regressor": _to_dense(d["J_regressor"]),
             "weights": _to_dense(d["weights"]),
             "parents": parents,
             "faces": np.asarray(d["f"], dtype=np.int64)}
        if cache:
            SMPL_ASSET_NPZ.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(SMPL_ASSET_NPZ, **M)
    if path is None:
        _SMPL_MODEL = M
    return M


def _rigid(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(...,3,3) + (...,3) -> homogeneous transform (...,4,4)"""
    G = np.zeros(R.shape[:-2] + (4, 4))
    G[..., :3, :3] = R
    G[..., :3, 3] = t
    G[..., 3, 3] = 1.0
    return G


def smpl_forward(global_orient: np.ndarray, body_pose: np.ndarray, betas: np.ndarray,
                 transl: np.ndarray | None = None, with_vertices: bool = False,
                 model: dict | None = None, chunk: int = 64):
    """SMPL forward pass in plain numpy.

    body_pose has 63 values (21 joints); the last two hand joints are set to zero, following the GVHMR convention.
    Returns joints (T,24,3); with with_vertices=True, (joints, vertices (T,6890,3)).
    If betas are constant over frames, the shape is computed once, which is much faster.
    """
    M = model or load_smpl_model()
    go = np.asarray(global_orient, np.float64).reshape(-1, 3)
    bp = np.asarray(body_pose, np.float64).reshape(len(go), -1)
    be = np.asarray(betas, np.float64)
    if be.ndim == 2:
        if not np.allclose(be, be[0]):
            print("[warn] betas vary over frames; the shape is computed from the first frame only", file=sys.stderr)
        be = be[0]
    nb = M["shapedirs"].shape[-1]
    be = be[:nb]
    T = len(go)

    v_shaped = M["v_template"] + M["shapedirs"] @ be              # (6890,3)
    J = M["J_regressor"] @ v_shaped                                # (24,3)
    n_body = bp.shape[1] // 3
    pose = np.concatenate([go[:, None, :], bp.reshape(T, n_body, 3),
                           np.zeros((T, 23 - n_body, 3))], axis=1)  # (T,24,3)
    R = axis_angle_to_matrix(pose)                                  # (T,24,3,3)

    parents = M["parents"]
    J_rel = J.copy()
    J_rel[1:] -= J[parents[1:]]
    G = np.zeros((T, 24, 4, 4))
    G[:, 0] = _rigid(R[:, 0], np.broadcast_to(J_rel[0], (T, 3)))
    for i in range(1, 24):
        G[:, i] = G[:, parents[i]] @ _rigid(R[:, i], np.broadcast_to(J_rel[i], (T, 3)))
    joints = G[:, :, :3, 3]
    if transl is not None:
        joints = joints + np.asarray(transl, np.float64).reshape(T, 1, 3)
    if not with_vertices:
        return joints.astype(np.float32)

    pose_feat = (R[:, 1:] - np.eye(3)).reshape(T, -1)               # (T,207)
    G_rel = G.copy()
    G_rel[..., :3, 3] -= np.einsum("tjkl,jl->tjk", G[..., :3, :3], J)
    verts = np.empty((T, M["v_template"].shape[0], 3), np.float32)
    ones = np.ones((M["v_template"].shape[0], 1))
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        vp = v_shaped + np.einsum("vdp,tp->tvd", M["posedirs"], pose_feat[s:e])
        Tm = np.einsum("vj,tjkl->tvkl", M["weights"], G_rel[s:e])
        vh = np.concatenate([vp, np.broadcast_to(ones, vp.shape[:2] + (1,))], -1)
        v = np.einsum("tvkl,tvl->tvk", Tm[..., :3, :], vh)
        if transl is not None:
            v = v + np.asarray(transl, np.float64).reshape(T, 1, 3)[s:e]
        verts[s:e] = v
    return joints.astype(np.float32), verts


def smpl_joints(sample_or_arrays, with_vertices: bool = False, model: dict | None = None,
                **kw):
    """SMPL forward pass of one sample; returns world-coordinate joints (T,24,3) (root translation included)."""
    m = motion_arrays(sample_or_arrays) if "smpl_transl" in sample_or_arrays else sample_or_arrays
    return smpl_forward(m["global_orient"], m["body_pose"], m["betas"], m["transl"],
                        with_vertices=with_vertices, model=model, **kw)


EXIT_ERROR = 1


EXIT_USAGE = 2


class ToolError(Exception):
    exit_code = EXIT_ERROR


class UsageError(ToolError):
    exit_code = EXIT_USAGE


def matrix_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Rotation matrix (...,3,3) -> 6D (...,6): the first two **rows** of R."""
    R = np.asarray(R, dtype=np.float32)
    return np.concatenate([R[..., 0, :], R[..., 1, :]], axis=-1)


def rot6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    """Equivalent of the toolkit's rot6d_to_rotmat (a local copy, to avoid a hard dependency)."""
    d6 = np.asarray(d6, dtype=np.float64)
    a1, a2 = d6[..., :3], d6[..., 3:]
    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    b1 = a1 / np.where(n1 > 1e-8, n1, 1.0)
    b2_ = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    n2 = np.linalg.norm(b2_, axis=-1, keepdims=True)
    b2 = b2_ / np.where(n2 > 1e-8, n2, 1.0)
    return np.stack([b1, b2, np.cross(b1, b2, axis=-1)], axis=-2)
