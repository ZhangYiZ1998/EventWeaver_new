"""Reconstruction diagnostics of the six-part VAE.

The diagnostics of the VAE pilot, one by one:

============================  ===========================================
Diagnostic                    Implementation in this module
============================  ===========================================
per-part reconstruction loss  :func:`per_part_recon`
geodesic error (6D -> SO(3))  :func:`rotation_geodesic_deg`
FK MPJPE of the whole body    :func:`fk_mpjpe`
drift of the integrated root  :func:`root_drift`
per-part KL                   given by :mod:`eventweaver.latent.vae_loss`
per-part latent mean / std    :func:`latent_stats`
latent range / outliers       :func:`latent_stats`
============================  ===========================================

**Why the reconstruction loss alone is not enough**: `smooth_l1` is computed on the abstract 141-D coordinates; its decrease does not mean
the motion is right. The 6D representation over-parameterises rotations (several 6D values are equivalent after Gram-Schmidt),
and the root channels are **increments** -- tiny per-frame errors can integrate into large trajectory drift.
So the checks must land on **observable physical quantities**: angles (degrees), joint positions (metres), trajectory drift (metres).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

import torch

from .part_split import PART_ORDER, PartSplit

__all__ = [
    "fk_mpjpe",
    "latent_stats",
    "per_part_recon",
    "root_drift",
    "rotation_geodesic_deg",
]

from eventweaver.motion import repr141  # noqa: E402


def _valid_mask(lengths: torch.Tensor, horizon: int) -> torch.Tensor:
    return torch.arange(horizon, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)


def _rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """``[..., 6]`` -> ``[..., 3, 3]``, Gram-Schmidt.

    Consistent with the 6D convention of eventweaver/motion/repr141.py: the 6D are the **first two rows** of the rotation matrix
    (not the first two columns), flattened row-major.
    """
    a1, a2 = x[..., 0:3], x[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def rotation_geodesic_deg(
    pred: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor
) -> dict[str, float]:
    """Geodesic error (degrees) of the 126-D joint rotation block.

    6D is converted to SO(3) before comparing angles. **The L2 of 6D must not be compared directly**: 6D is over-parameterised,
    and numeric differences are not proportional to angle differences.

    Args:
        pred: reconstructed 141-D, ``[B, T, 141]``.
        target: ground truth, same shape.
        lengths: valid frames ``[B]``.

    Returns:
        ``mean_deg`` / ``median_deg`` / ``p95_deg`` / ``max_deg``.
    """
    sl = repr141.S_BODY
    n_joints = (sl.stop - sl.start) // 6
    shape = (*pred.shape[:2], n_joints, 6)
    rp = _rot6d_to_matrix(pred[..., sl].reshape(shape))
    rt = _rot6d_to_matrix(target[..., sl].reshape(shape))
    # trace of the relative rotation -> angle; clamp so that floating-point overshoot cannot make acos NaN
    rel = rp.transpose(-1, -2) @ rt
    cos = ((rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]) - 1.0) * 0.5
    ang = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))            # [B, T, J]
    m = _valid_mask(lengths, pred.shape[1]).unsqueeze(-1).expand_as(ang)
    vals = ang[m]
    return {
        "mean_deg": float(vals.mean()),
        "median_deg": float(vals.median()),
        "p95_deg": float(torch.quantile(vals.float(), 0.95)),
        "max_deg": float(vals.max()),
    }


def per_part_recon(
    pred: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor, part_split: PartSplit
) -> dict[str, float]:
    """Per-part mean absolute error (on the abstract 141-D coordinates), for relative comparison only."""
    err = (pred - target).abs()
    mask = _valid_mask(lengths, pred.shape[1]).unsqueeze(-1)
    out: dict[str, float] = {}
    for name, chunk in part_split.split(err).items():
        m = mask.expand_as(chunk)
        # torch.where instead of `x * mask`: multiplicative masking is right for finite values, but **inf*0 = nan**,
        # so an inf/nan at a masked position would poison the whole reduction (measured: perturbations of +-10 stay exactly 0,
        # +-50 overflow logvar.exp() and give nan). where replaces them at the source.
        out[name] = float(torch.where(m.expand_as(chunk).bool(), chunk,
                                      torch.zeros((), dtype=chunk.dtype, device=chunk.device)
                                      ).sum() / m.sum().clamp_min(1))
    return out


def root_drift(
    pred: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor
) -> dict[str, float]:
    """Drift (metres) of the trajectory integrated from the decoded root dynamics.

    The root is **incrementally** encoded (heading increment + heading-local planar velocity), so per-frame errors accumulate
    over time. This diagnostic rebuilds the trajectory with the recurrence of eventweaver/motion/repr141.py and compares end positions,
    a failure mode the reconstruction loss cannot see at all.
    """
    b, t, _ = pred.shape
    out_final, out_max = [], []
    for i in range(b):
        n = int(lengths[i])
        if n < 2:
            continue
        traj = {}
        for tag, src in (("pred", pred), ("gt", target)):
            dh = _rot6d_to_matrix(src[i, :n, repr141.S_DHEAD])        # [n,3,3]
            vel = src[i, :n, repr141.S_VEL]                           # [n,2]
            c = torch.eye(3, dtype=src.dtype, device=src.device)
            pos = torch.zeros(3, dtype=src.dtype, device=src.device)
            pts = [pos.clone()]
            for k in range(1, n):
                c_prev = c
                c = dh[k] @ c
                step = torch.stack([vel[k, 0], torch.zeros_like(vel[k, 0]), vel[k, 1]])
                pos = pos + c_prev.transpose(0, 1) @ step
                pts.append(pos.clone())
            traj[tag] = torch.stack(pts)
        d = (traj["pred"] - traj["gt"]).norm(dim=-1)
        out_final.append(float(d[-1]))
        out_max.append(float(d.max()))
    if not out_final:
        return {"final_drift_m_mean": 0.0, "final_drift_m_p95": 0.0, "max_drift_m_mean": 0.0}
    f = torch.tensor(out_final)
    return {
        "final_drift_m_mean": float(f.mean()),
        "final_drift_m_p95": float(torch.quantile(f, 0.95)),
        "max_drift_m_mean": float(torch.tensor(out_max).mean()),
    }


def fk_mpjpe(
    pred: torch.Tensor,
    target: torch.Tensor,
    lengths: torch.Tensor,
    parents: torch.Tensor,
    rest_offsets: torch.Tensor,
) -> dict[str, float]:
    """MPJPE (metres) after whole-body reassembly + forward kinematics.

    Only **root-relative** FK (root fixed at the origin), because the global trajectory error is measured separately by
    :func:`root_drift`; mixing them would not tell "is the pose right" from "did it drift".

    Args:
        parents: SMPL parent table ``[J]``, ``parents[0] == -1``.
        rest_offsets: offsets of the joints relative to their parents in the rest pose ``[J, 3]`` (metres).
    """
    sl = repr141.S_BODY
    n_body = (sl.stop - sl.start) // 6
    n_joints = n_body + 1                                            # +1 for the root
    if parents.numel() != n_joints:
        raise ValueError(f"parents has length {parents.numel()} != number of joints {n_joints}")

    def _fk(feat: torch.Tensor) -> torch.Tensor:
        b, t, _ = feat.shape
        rot = _rot6d_to_matrix(feat[..., sl].reshape(b, t, n_body, 6))
        eye = torch.eye(3, dtype=feat.dtype, device=feat.device).expand(b, t, 1, 3, 3)
        rot = torch.cat([eye, rot], dim=2)                           # root orientation set to identity
        gr = [rot[:, :, 0]]
        gp = [torch.zeros(b, t, 3, dtype=feat.dtype, device=feat.device)]
        for j in range(1, n_joints):
            pj = int(parents[j])
            gr.append(gr[pj] @ rot[:, :, j])
            off = rest_offsets[j].to(feat.dtype).view(1, 1, 3, 1)
            gp.append(gp[pj] + (gr[pj] @ off).squeeze(-1))
        return torch.stack(gp, dim=2)                                # [B,T,J,3]

    d = (_fk(pred) - _fk(target)).norm(dim=-1)                       # [B,T,J]
    m = _valid_mask(lengths, pred.shape[1]).unsqueeze(-1).expand_as(d)
    vals = d[m]
    return {
        "mpjpe_m_mean": float(vals.mean()),
        "mpjpe_m_median": float(vals.median()),
        "mpjpe_m_p95": float(torch.quantile(vals.float(), 0.95)),
    }


def latent_stats(z: torch.Tensor, lengths: torch.Tensor) -> dict[str, dict[str, float]]:
    """Per-part latent mean / std / extremes / outlier ratio.

    A weak KL can make the latent scales of the parts differ by orders of magnitude, so that the flow loss of the downstream DiT
    is dominated by one part. **Audit the distribution first, then decide whether to change the KL or add a fixed standardisation**,
    rather than adding a learnable normalisation layer right away.
    """
    mask = _valid_mask(lengths, z.shape[1])                          # [B, T']
    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(PART_ORDER):
        v = z[:, :, i][mask]                                         # [N, D]
        out[name] = {
            "mean": float(v.mean()),
            "std": float(v.std()),
            "min": float(v.min()),
            "max": float(v.max()),
            "abs_gt_5_frac": float((v.abs() > 5).float().mean()),
        }
    stds = torch.tensor([out[n]["std"] for n in PART_ORDER])
    out["_summary"] = {
        "std_ratio_max_over_min": float(stds.max() / stds.min().clamp_min(1e-8)),
        "note_threshold": 3.0,
    }
    return out
