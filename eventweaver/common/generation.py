"""Helpers shared by the generation scripts: caption pool, deterministic batch layout, per-batch seeds and
atomic writers (copied from the paper's generation tools)."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import numpy as np


B0E1_ROWS_SHA256 = '4fccf04098f44a9e2e172ebaa6fa19c7f545fda06fa00683f1f37d107b5835c2'


N_TEST = 6128


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def batch_seed(seed, batch_id, ids):
    return int(digest({'seed': seed, 'batch': batch_id, 'ids': ids})[:8], 16) % (2**31)


def caption_rows():
    """Same fields and order as the part-latent baseline's test dataset (whole sequences)."""
    from eventweaver.data.foundation import LongSequenceDataset
    raw = LongSequenceDataset('test')
    return [dict(key=r['sample_id'], length=r['length'], text=r['caption'],
                 source_group_id=r['source_group_id'], start=r['start']) for r in raw.rows]


def layout(rows, batch_size):
    """Sort by (length, index), then cut consecutive blocks: similar lengths per batch, little padding; deterministic, nothing dropped or repeated."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i]['length'], i))
    batches = [order[i:i+batch_size] for i in range(0, len(order), batch_size)]
    if sorted(i for b in batches for i in b) != list(range(len(rows))):
        raise ValueError('batch layout drops or repeats samples')
    return batches


# Upstream-default sampler settings (from the paper's generation tools).
SAMPLERS = {
    'motionlab': dict(cond_scale=2.5, sampling_timesteps=50,
                      source='MotionLab configs/config_rfmotion_text.yaml:57 '
                             'text_guidance_scale 2.5; steps = sampling_timesteps 50 '
                             '(eventweaver/backbones/motionlab/configs/motionlab_v1.json)'),
}
