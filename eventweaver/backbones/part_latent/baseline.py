"""One B0 architecture and one input pipeline, with event/fullseq data views."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from eventweaver import paths as _paths
from eventweaver.data.foundation import F

HERE=Path(__file__).resolve().parent
PROJECT=_paths.REPO_ROOT


def setup():
    """Kept for API compatibility: all modules are regular package imports now."""


def settings():return json.loads((HERE/'configs/b0_shared_v1.json').read_text())


def model_class():
    from eventweaver.backbones.part_latent import model as mod
    return mod


def build_model():
    m=model_class();return m.BModel(m.BConfig(**settings()['backbone']))


def text_cache():
    setup()
    from eventweaver.latent.text_cond import TextConditionCache
    return TextConditionCache(F/'inputs/long_text_cache/token_embeddings')


class BaselineDataset:
    def __init__(self,unit,split,cache,overfit_n=0):
        from eventweaver.data.foundation import LongSequenceDataset,EventDataset
        if unit not in ('event','fullseq'):raise ValueError(unit)
        self.raw=(EventDataset(split,include_train_mirror=split=='train') if unit=='event' else LongSequenceDataset(split))
        self.unit=unit;self.cache=cache
        self.positions=list(range(len(self.raw)))[:overfit_n or None]
        self.rows=[]
        for i in self.positions:
            r=self.raw.rows[i]
            self.rows.append({'key':r['clip_id'] if unit=='event' else r['sample_id'],
                              'length':r['n_frames'] if unit=='event' else r['length'],
                              'text':r['local_text'] if unit=='event' else r['caption'],
                              'source_group_id':r['source_group_id'],
                              'start':r['clip_half_open'][0] if unit=='event' else r['start']})
        self.text_rows=cache.rows_for([r['text'] for r in self.rows])
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        import numpy as np
        import torch
        x=self.raw[self.positions[i]];r=self.rows[i]
        return {'sample_id':r['key'],'length':r['length'],'feat':torch.from_numpy(np.array(x['feat141'],dtype=np.float32,copy=True)),
                'text':r['text'],'domain_id':r['source_group_id'],'crop_start':r['start'],
                'text_emb':self.cache.emb_row(self.text_rows[i])}


def collate(items,contract):
    from eventweaver.latent.data import collate_windows
    return collate_windows(items,contract)


def audit_full_train(dataset, sampler=None):
    """Compare actual training rows against independently read paper indices.

    Storage shard names never select training membership. A base-only subset,
    missing mirrors, duplicates, or a dropping sampler must fail before updates.
    Diagnostic overfit runs intentionally do not call this guard.
    """
    from collections import Counter
    unit=dataset.unit
    paths=([F/'datasets/long_sequence/train/index.jsonl'] if unit=='fullseq' else
           [F/'datasets/event'/sp/'clips.jsonl' for sp in ('train','mirror_train')])
    refs=[json.loads(line) for path in paths for line in path.open()]
    def signature(r):
        return (r['clip_id'],r['n_frames'],r['local_text'],r['clip_half_open'][0],r['source_group_id']) if unit=='event' else (
            r['sample_id'],r['length'],r['caption'],r['start'],r['source_group_id'])
    expected=[signature(r) for r in refs]
    actual=[(r['key'],r['length'],r['text'],r['start'],r['source_group_id']) for r in dataset.rows]
    if len({r[0] for r in expected})!=len(expected) or Counter(actual)!=Counter(expected):
        raise ValueError(f'{unit}: actual train is not the complete frozen paper train')
    if len(actual)!=settings()['units'][unit]['n_train']:
        raise ValueError('Frozen train count differs from configured count')
    master_rows=[json.loads(s) for s in (F/'datasets/long_sequence/train/index.jsonl').open()]
    master_keys={r['sample_id'] for r in master_rows}
    train_ids=set((F/'splits/train_motion_ids.txt').read_text().split())
    ids={r['motion'].removeprefix('M') for r in master_rows}
    if ids!=train_ids:raise ValueError('FullSeq does not cover the complete paper train motion ID list')
    for sp in ('val','test'):
        if ids.intersection((F/f'splits/{sp}_motion_ids.txt').read_text().split()):
            raise ValueError('Train/validation/test motion ID overlap')
    if unit=='event' and any(r['master_key'] not in master_keys for r in refs):
        raise ValueError('Event is outside the full-train caption bank')
    report={'unit':unit,'n_train':len(actual),'all_frozen_rows_present_once':True,
            'row_signature_sha256':hashlib.sha256(json.dumps(expected,ensure_ascii=False).encode()).hexdigest(),
            'paper_train_motion_ids':len(train_ids),'base_adapt_filter':False,
            'mirror_included':unit=='event' or any(r['mirror'] for r in refs)}
    if unit=='fullseq':report['storage_shards']=dict(Counter(r['source_shard'] for r in refs))
    else:
        event_ids={r['sample_id'].removeprefix('M') for r in refs}
        report.update(original_train=sum(r['split']=='train' for r in refs),mirror_train=sum(r['split']=='mirror_train' for r in refs),
                      covered_motion_ids=len(event_ids),motion_ids_without_retained_event=len(train_ids-event_ids))
    if sampler is not None:
        positions=[i for batch in sampler for i in batch]
        if sorted(positions)!=list(range(len(dataset))):raise ValueError('Sampler drops or duplicates train rows')
        report.update(batches_per_epoch=len(sampler),sampler_covers_all_rows_once=True,drop_last=sampler.drop_last)
    return report


def build_vae(device,norm):
    setup()
    import torch
    from eventweaver.latent.six_part_vae import SixPartCausalVAE,SixPartVAEConfig
    from eventweaver.latent.part_split import PartSplit
    ck=torch.load(_paths.asset_dir('generators')/'part_vae.pt',map_location='cpu',weights_only=False)
    if ck.get('feat_norm_sha256')!=norm.sha256:raise ValueError('VAE normalizer mismatch')
    cfg=SixPartVAEConfig(**{k:v for k,v in ck['cfg'].items() if k in SixPartVAEConfig.__dataclass_fields__})
    vae=SixPartCausalVAE(cfg,PartSplit.from_spec()).to(device).eval()
    vae.load_state_dict(ck['model'],strict=True)
    for p in vae.parameters():p.requires_grad_(False)
    return vae,ck


def encode_latents(vae,batch,args,epoch,device,norm):
    import torch
    if args.latent_source!='mu':raise ValueError('Shared baseline uses posterior mean for both units')
    with torch.no_grad():
        feat=batch['feat'].to(device);lengths=batch['valid_frames'].to(device)
        valid=torch.arange(feat.shape[1],device=device)[None,:]<lengths[:,None]
        feat=norm(feat)*valid[...,None].to(feat.dtype)
        _,mu,_=vae.encode(feat,vae.make_generators(args.seed,batch['sample_ids'],epoch))
    return mu.detach()


def component_fingerprint():
    """sha256 over this backbone's source files (recorded in checkpoints written by this release)."""
    return _paths.source_fingerprint(HERE)


def training_contracts():
    return {'data_root':str(F),
            'dataset_reader_sha256':hashlib.sha256((_paths.PKG/'data/foundation.py').read_bytes()).hexdigest(),
            'vae_sha256':_paths.file_sha256(_paths.asset_dir('generators')/'part_vae.pt'),
            'text_cache_index_sha256':hashlib.sha256((F/'inputs/long_text_cache/token_embeddings/distilbert-base-uncased_index.json').read_bytes()).hexdigest()}


def verify_component():
    """Checkpoint identity is verified by file sha256 and model configuration when loading."""
    return {}


def describe(unit,cache=None):
    cache=cache or text_cache();c=settings()
    train=BaselineDataset(unit,'train',cache);val=BaselineDataset(unit,'val',cache)
    assert len(train)==c['units'][unit]['n_train'] and len(val)==c['units'][unit]['n_val']
    return {'unit':unit,'n_train':len(train),'n_val':len(val),'missing_texts':0,'backbone':c['backbone'],
            'same_architecture_for_both_units':True,'generator_component_sha256':component_fingerprint(),
            'text_cache_index_sha256':hashlib.sha256((cache.cache_dir/'distilbert-base-uncased_index.json').read_bytes()).hexdigest(),
            'event_evaluator_required_for_training':False}
