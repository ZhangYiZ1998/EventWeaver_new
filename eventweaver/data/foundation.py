"""Raw 141D dataset interfaces. All endpoints exposed here are [start,end)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from eventweaver import paths as _paths

F = _paths.data_root()   # same layout as the paper foundation: datasets/, inputs/, splits/
DATA_VERSION = '20261031_v1'   # the paper's data version; scripts/prepare_data.py rebuilds it file by file


class LongSequenceDataset:
    def __init__(self,split='train',train_frame_disjoint=False):
        if split not in ('train','val','test'):raise ValueError(split)
        name='train_frame_disjoint.jsonl' if train_frame_disjoint else 'index.jsonl'
        self.rows=[json.loads(s) for s in (F/f'datasets/long_sequence/{split}/{name}').open()]
        self.banks={};self.offsets={}
        for shard in sorted({r['source_shard'] for r in self.rows}):
            d=F/'datasets/long_sequence/shards'/shard
            self.banks[shard]=np.load(d/'feat141.npy',mmap_mode='r')
            self.offsets[shard]=np.load(d/'offsets.npy',mmap_mode='r')
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];sp=r['source_shard'];a,b=self.offsets[sp][r['source_row']]
        return {'feat141':np.asarray(self.banks[sp][a:b]),'text':r['caption'],'metadata':r}


class EventDataset:
    def __init__(self,split='train',include_train_mirror=False,train_frame_disjoint=False):
        if split not in ('train','val','test'):raise ValueError(split)
        if include_train_mirror and split!='train':raise ValueError('mirror augmentation is train only')
        self.rows=[];self.locations=[];self.banks={}
        for sp in [split]+(['mirror_train'] if include_train_mirror else []):
            d=F/'datasets/event'/sp;rows=[json.loads(s) for s in (d/'clips.jsonl').open()]
            off=np.load(d/'offsets.npy');self.banks[sp]=np.load(d/'feat141.npy',mmap_mode='r')
            for r,(a,b) in zip(rows,off):
                if train_frame_disjoint and r['train_frame_overlap'] is not False:continue
                self.rows.append(r);self.locations.append((sp,int(a),int(b)))
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];sp,a,b=self.locations[i]
        return {'feat141':np.asarray(self.banks[sp][a:b]),'text':r['local_text'],'metadata':r}


def long_rows(split='test'):
    return [json.loads(s) for s in (F/f'datasets/long_sequence/{split}/index.jsonl').open()]


def event_rows(split='test'):
    return [json.loads(s) for s in (F/f'datasets/event/{split}/clips.jsonl').open()]
