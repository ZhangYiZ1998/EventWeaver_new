"""D1 adapter to the unchanged, hash-verified B0 training infrastructure."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from eventweaver.backbones.part_latent import baseline as base
from .data import FusionDataset, collate
from .model import BConfig, EventFusionModel

HERE = Path(__file__).resolve().parent
PROJECT, F = base.PROJECT, base.F
setup, text_cache = base.setup, base.text_cache
build_vae, encode_latents = base.build_vae, base.encode_latents
BaselineDataset = FusionDataset


def settings():
    return base.settings()


def fusion_settings():
    return json.loads((HERE/'config.json').read_text())


def build_model():
    cfg = fusion_settings()
    return EventFusionModel(BConfig(**settings()['backbone']), cfg['event_dim'], cfg['fusion_hidden'])


def component_fingerprint():
    """sha256 over the source files of the base model and this adapter."""
    from eventweaver import paths as _paths
    return _paths.source_fingerprint(HERE.parent)


def verify_component():
    """Checkpoint identity is verified by file sha256 and model configuration when loading."""
    return {}


def training_contracts():
    result = base.training_contracts()
    result['event_label_sha256'] = {
        sp: hashlib.sha256((F/f'datasets/event/{sp}/clips.jsonl').read_bytes()).hexdigest()
        for sp in ('train', 'mirror_train', 'val', 'test')}
    result['condition_policy_sha256'] = hashlib.sha256((HERE/'config.json').read_bytes()).hexdigest()
    return result


def audit_full_train(dataset, sampler=None):
    result = base.audit_full_train(dataset, sampler)
    result['event_annotation_coverage'] = dict(dataset.coverage)
    result['condition_origin'] = 'Oracle/GT-derived Condition'
    result['dropped_for_parse_failure'] = 0
    return result


def describe(unit, cache=None):
    cache = cache or text_cache()
    train = FusionDataset(unit, 'train', cache)
    val = FusionDataset(unit, 'val', cache)
    return {'unit': unit, 'architecture': 'D1-E1 B0 input Event fusion',
            'n_train': len(train), 'n_val': len(val), 'backbone': settings()['backbone'],
            'fusion': fusion_settings(), 'train': dict(train.coverage), 'val': dict(val.coverage),
            'base_full_train_audit': audit_full_train(train),
            'component_sha256': component_fingerprint(), 'base_component_sha256': base.component_fingerprint(),
            'note': 'Existing source-overlap split retained for engineering; not source-disjoint.'}
