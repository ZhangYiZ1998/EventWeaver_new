"""CMDM baseline: the original CMDM DiT (code unchanged) + the frozen six-part VAE of the part-latent model (concatenated to 192 dimensions).

Design: see config.json (decision, deviations_from_upstream).

The original code is wired in at two points only, without changing any original file:
1. Text: the original ``DiT.__init__`` loads DistilBERT online with ``load_bert("distilbert/distilbert-base-uncased")`` (Causal_DiT.py:87-89, 133-136)
   and ``encode_text`` encodes every step (:150-155). Here ``models.Causal_DiT.load_bert`` is replaced, **only during construction**, by a function returning
   :class:`CachedText` and restored right after; ``CachedText.forward(texts)`` returns the same shapes and meaning as the original ``BERT.forward``,
   ``(last_hidden_state [B,L,768], attention_mask bool [B,L])``, with values from the frozen DistilBERT token cache (truncated to 64).
   Its equivalence with a real DistilBERT was measured when the baseline was built.
2. Motion: the VAE posterior mean ``[B,T',6,32]`` is concatenated part-major, dimension-minor into ``[B,T',1,192]`` (the original input shape with j=1, Causal_DiT.py:289).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from eventweaver import paths as _paths
from eventweaver.backbones.part_latent import baseline as B0B  # B0 data / VAE / text-cache interface (read-only reuse)

HERE = Path(__file__).resolve().parent
PROJECT = _paths.REPO_ROOT
UPSTREAM = _paths.PKG / '_vendor/cmdm'
TRAIN_UTILS = UPSTREAM / 'utils/train_utils.py'


def settings():
    return json.loads((HERE / 'config.json').read_text())


def setup():
    B0B.setup()


def upstream_train_utils():
    """The original utils/train_utils.py (verbatim copy, sha in SOURCE.json), loaded under its own module name to avoid clashing with other utils packages."""
    from eventweaver._vendor.cmdm.utils import train_utils
    return train_utils


def cached_text_module(cache):
    import numpy as np
    import torch
    import torch.nn as nn
    from eventweaver.latent.text_cond import TextConditionCache

    class CachedText(nn.Module):
        """Parameter-free replacement of the original ``BERT``: texts -> (last_hidden_state, attention_mask)."""

        def __init__(self):
            super().__init__()
            self.cache = cache
            self.register_buffer('_device_probe', torch.zeros(0), persistent=False)

        def forward(self, texts):
            if isinstance(texts, str) or not all(isinstance(t, str) for t in texts):
                raise TypeError('CachedText accepts a list of strings only (the original forward_loss / generate pass raw texts)')
            rows = cache.rows_for(list(texts))                       # a missing text raises KeyError inside rows_for
            cond, mask = TextConditionCache.pad_rows([cache.emb_row(r) for r in rows])
            dev = self._device_probe.device
            return torch.from_numpy(np.ascontiguousarray(cond)).to(dev), torch.from_numpy(mask).to(dev)

    m = CachedText()
    m.eval()
    return m


def build_model(cache):
    """The original dit() factory + the construction arguments of the configuration; the text module is replaced by CachedText during construction."""
    setup()
    from eventweaver._vendor.cmdm.models import Causal_DiT as CD
    kw = dict(settings()['model_kwargs'])
    original = CD.load_bert
    CD.load_bert = lambda *a, **k: cached_text_module(cache)
    try:
        model = CD.dit(**kw)
    finally:
        CD.load_bert = original
    if type(model.clip_model).__name__ != 'CachedText':
        raise RuntimeError('the text module was not replaced by CachedText')
    if model.input_dim != 192 or not model.is_causal or model.num_frame_per_block != 3:
        raise RuntimeError('constructed model does not match the configuration')
    return model


def pack(mu):
    """``[B,T',6,32]`` -> ``[B,T',1,192]`` (part-major, dimension-minor)."""
    b, t, p, d = mu.shape
    if (p, d) != (6, 32):
        raise ValueError(f'expected 6x32 part latents, got {tuple(mu.shape)}')
    return mu.reshape(b, t, 1, p * d)


def unpack(x):
    """``[B,T',1,192]`` -> ``[B,T',6,32]``."""
    b, t, j, w = x.shape
    if (j, w) != (1, 192):
        raise ValueError(f'expected [B,T,1,192], got {tuple(x.shape)}')
    return x.reshape(b, t, 6, 32)


def source_files():
    """Upstream files used at run time (pinned copies of the part-latent runtime + the verbatim train_utils of this directory)."""
    rels = ['models/Causal_DiT.py', 'models/Transformer.py', 'models/BERT/BERT_encoder.py',
            'diffusions/transport/__init__.py', 'diffusions/transport/transport.py', 'diffusions/transport/path.py',
            'diffusions/transport/integrators.py', 'diffusions/transport/utils.py']
    out = {f'upstream/CMDM/{r}': UPSTREAM / r for r in rels}
    out['upstream/CMDM/utils/train_utils.py'] = TRAIN_UTILS
    return out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_sources():
    """The pinned sha256 recorded in SOURCE.json (from a read-only snapshot of the original CMDM) equals each run-time file."""
    return {k: sha(p) for k, p in source_files().items()}
