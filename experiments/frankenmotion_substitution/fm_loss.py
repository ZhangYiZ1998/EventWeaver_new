"""Corrected reconstruction loss for FrankenMotion on 141-D motion (the official source is not changed; a subclass of
GaussianDiffusion replaces its reconstruction loss).

Official (src/model/gaussian.py of FrankenMotion):
  - WeightedMSELoss(reduction='mean') averages over the T_max x 549 elements of each sample, then over samples. Padding
    frames and the 408 local-text dimensions zeroed by inpainting have zero error but stay in the denominator, so the
    weight of a frame is proportional to 1 / T_max and depends on the batch it lands in.
  - Without explicit weights the first 4 dimensions are multiplied by root_weight = 5; in the official 205-D features
    those are the root, in the 141-D features used here [0:4] belong to the first non-root joint.
This loss:
  loss = sum(valid * w * e^2) / sum(valid) over the whole batch;
  valid = valid frames (batch['mask']) x inpainted motion dimensions (the columns where batch['inpainting_mask'] = 1,
  i.e. the first 141 under t2m);
  w = 1, and masked_root_weight on root_dims (the 141-D root dimensions, the semantic counterpart of the official
  first 4).
diffusion_step itself is the official one (super()); the valid mask of the batch is handed to the loss before the call
and cleared after it -- without it the loss raises instead of silently falling back to the official form.
zero_local (the caption-only control): same structure and recipe; the 408 local-text dimensions of the denoiser input
are the normalised-space 0 in training and inference; the whole-sequence caption condition is unchanged.
"""
import torch
from torch import nn

from src.model.gaussian import GaussianDiffusion

MOTION_DIM = 141


class MaskedRootWeightedMSE(nn.Module):
    def __init__(self, n_feats: int, root_dims, root_weight: float):
        super().__init__()
        root_dims = [int(d) for d in root_dims]
        assert root_dims and len(set(root_dims)) == len(root_dims), root_dims
        assert all(0 <= d < MOTION_DIM for d in root_dims), f'root_dims must lie within the 141 motion dimensions: {root_dims}'
        w = torch.ones(n_feats)
        w[root_dims] = float(root_weight)
        self.register_buffer('w', w, persistent=False)
        self.root_dims = root_dims
        self.valid = None

    def forward(self, target, pred):
        v = self.valid
        if v is None:
            raise RuntimeError('MaskedRootWeightedMSE has no valid mask for this batch (call it through GaussianDiffusionMasked.diffusion_step)')
        assert v.shape == target.shape == pred.shape, (v.shape, target.shape, pred.shape)
        n = v.sum()
        assert n > 0
        e2 = (pred.float() - target.float()) ** 2 * self.w.to(target.device)
        return torch.where(v, e2, torch.zeros_like(e2)).sum() / n


def valid_elements(batch):
    """(B, T, D) bool: valid frames x inpainted motion dimensions. Under t2m the inpainting_mask must exist and its
    columns equal to 1 must be exactly the first 141."""
    assert 'inpainting_mask' in batch, 'only t2m is supported (collate builds inpainting_mask)'
    m = batch['mask'].bool()                                   # (B, T)
    im = batch['inpainting_mask']                              # (T, D)
    assert im.dim() == 2 and im.shape[0] == m.shape[1], (im.shape, m.shape)
    cols = im[0] > 0.5
    assert torch.all((im > 0.5) == cols[None]), 'inpainting_mask differs between frames'
    assert int(cols.sum()) == MOTION_DIM and bool(cols[:MOTION_DIM].all()), 'the motion dimensions are not the first 141 columns'
    return m[:, :, None] & cols[None, None, :]


def zero_local_batch(batch):
    """Caption-only control: a shallow copy whose stats_mask local-text columns (>= 141) are 0. The official code
    multiplies by stats_mask after normalisation (training and inference), which is how unknown segments become the
    normalised-space 0, and the unconditional CFG branch zeroes the same 408 dimensions; after this the denoiser sees
    0 in every local dimension, i.e. every part of every frame is unknown. The original batch is not changed."""
    assert 'stats_mask' in batch, 'the caption-only control needs stats_mask (always present in the official t2m dataset)'
    sm = batch['stats_mask']
    assert sm.dim() == 3 and sm.shape[2] > MOTION_DIM and sm.shape[:2] == batch['x'].shape[:2], sm.shape
    # motion columns: 1 on valid frames, 0 on padding (collate pads with 0)
    want = batch['mask'].to(sm.dtype)[:, :, None].expand(-1, -1, MOTION_DIM)
    assert torch.equal(sm[:, :, :MOTION_DIM], want), 'the motion columns of stats_mask differ from the valid-frame mask'
    out = dict(batch)
    out['stats_mask'] = sm.clone()
    out['stats_mask'][:, :, MOTION_DIM:] = 0
    return out


class GaussianDiffusionMasked(GaussianDiffusion):
    def __init__(self, *args, root_dims=None, masked_root_weight: float = 5.0, zero_local: bool = False, **kw):
        super().__init__(*args, **kw)
        assert self.loss_type == 'WeightedMSE', self.loss_type   # only the branch the official configuration uses
        assert root_dims is not None, 'GaussianDiffusionMasked needs explicit root_dims'
        assert isinstance(zero_local, bool), zero_local
        self.reconstruction_loss = MaskedRootWeightedMSE(self.denoiser.nfeats, list(root_dims), masked_root_weight)
        self.zero_local = zero_local

    def diffusion_step(self, batch, batch_idx, training=False):
        assert not self.uni
        if self.zero_local:
            batch = zero_local_batch(batch)
        self.reconstruction_loss.valid = valid_elements(batch)
        try:
            return super().diffusion_step(batch, batch_idx, training=training)
        finally:
            self.reconstruction_loss.valid = None

    def batch_forward(self, batch, *args, **kw):
        if self.zero_local:
            assert 'inpainting_mask' in batch, 'inference of the caption-only control must use t2m inpainting (local dimensions fixed to 0)'
            batch = zero_local_batch(batch)
        return super().batch_forward(batch, *args, **kw)

    def text_forward(self, *args, **kw):
        if self.zero_local:   # the official text_forward generates all 549 dimensions from noise; local ones would not stay 0
            raise RuntimeError('the caption-only control can only sample through batch_forward (local dimensions fixed to 0)')
        return super().text_forward(*args, **kw)
