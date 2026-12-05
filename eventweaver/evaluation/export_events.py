#!/usr/bin/env python3
"""Export frozen parser/Judge timeline crops from a complete FullSeq 141D bank.

Reuses the paper-owned b_event_clips/crop141 method. Does not re-localize on
generated motion, reparse captions, change labels, or silently discard events.
--from-frozen-gt exercises the SAME exporter on GT as a CPU integration control.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from eventweaver import paths as _paths
from eventweaver.data.foundation import DATA_VERSION, F, long_rows, event_rows
from eventweaver.common.bank_contract import check_bank

sha = _paths.file_sha256


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path); tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(tmp,path)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def mapping(masters, events):
    by = {r['sample_id']:r for r in masters}
    if len(by) != len(masters) or len({r['clip_id'] for r in events}) != len(events):
        raise ValueError('Duplicate FullSeq/Event reference ID')
    result = []
    for r in events:
        m = by[r['master_key']]
        a,b = r['clip_half_open']; n = r['n_frames']
        if (m['motion'] != r['motion_source_id'] or m['split'] != r['split']
                or not m['start'] <= a < b <= m['end'] or b-a != n
                or n <= 0 or n%4 or m['length'] != m['end']-m['start']):
            raise ValueError(f'Invalid same-motion crop: {r["clip_id"]}')
        wa,wz = r['window']
        s,z = max(wa,m['start']),min(wz+1,m['end'])
        if not s < z:
            raise ValueError('Empty semantic window')
        result.append(dict(clip_id=r['clip_id'],master_key=r['master_key'],n_frames=n,
            motion_source_id=r['motion_source_id'],source_group_id=r['source_group_id'],
            clip_half_open_source=[a,b],clip_half_open_local=[a-m['start'],b-m['start']],
            semantic_window_inclusive_source=r['window'],semantic_window_half_open_local=[s-m['start'],z-m['start']],
            caption_half_open_source=[m['start'],m['end']],verb=r['verb'],head=r['head'],
            local_text=r['local_text'],condition_origin='Oracle/GT-derived Condition',
            window_source='frozen_parser_6717271_J141V3_D5ESC2_reference_motion'))
    return result


def crop_runtime():
    from eventweaver.evaluation import crop141 as crop
    smpl = crop.rt._find_smpl_file()   # your SMPL neutral model (EVENTWEAVER_SMPL_MODEL / EVENTWEAVER_SMPL_DIR)
    crop._M = crop.rt.load_smpl_model(smpl, cache=False)
    return crop, {'eventweaver/evaluation/crop141.py': sha(Path(crop.__file__)), 'smpl_neutral_model': sha(smpl)}


def export(split, bank, out, from_gt=False):
    out = Path(out).resolve()
    if out.exists():
        raise ValueError('Use a new output directory')
    if bool(bank) == bool(from_gt):
        raise ValueError('Choose one source: --bank or --from-frozen-gt')
    masters, events = long_rows(split),event_rows(split)
    maps = mapping(masters,events)
    expected = {r['sample_id']:r['length'] for r in masters}
    if from_gt:
        from eventweaver.data.foundation import LongSequenceDataset,EventDataset
        ds=LongSequenceDataset(split); gt=EventDataset(split)
        pos={r['sample_id']:i for i,r in enumerate(ds.rows)}
        fetch=lambda sid: np.array(ds[pos[sid]]['feat141'],dtype=np.float32,copy=True)
        source=dict(kind='frozen_fullseq_GT_control',index_sha256=sha(F/f'datasets/long_sequence/{split}/index.jsonl'))
    else:
        bank=Path(bank).resolve();check_bank(bank,expected)
        with np.load(bank,allow_pickle=False) as z:
            ids=[str(s) for s in z['sample_ids']]; lengths=z['lengths']; raw=z['feat141']
        pos={sid:i for i,sid in enumerate(ids)}
        fetch=lambda sid: raw[pos[sid],:int(lengths[pos[sid]])]
        source=dict(kind='generated_fullseq_bank',path=str(bank),sha256=sha(bank))
    crop,code=crop_runtime()
    out.mkdir(parents=True); start=time.monotonic()
    groups=defaultdict(list)
    for i,m in enumerate(maps):groups[m['master_key']].append((i,m))
    arr=np.zeros((len(maps),max(m['n_frames'] for m in maps),141),np.float32)
    errors=[]; naive=[]; heights=[]; naive_heights=[]
    for counter,(sid,items) in enumerate(groups.items(),1):
        full=fetch(sid)
        if full.shape != (expected[sid],141) or not np.isfinite(full).all():
            raise ValueError(f'Invalid full sequence: {sid}')
        rel=crop.rel_joint_height(full)
        for i,m in items:
            a,b=m['clip_half_open_local']; x=crop.crop141(full,a,b,rel)
            if x.shape != (m['n_frames'],141) or not np.isfinite(x).all():
                raise ValueError('Invalid exported event')
            arr[i,:len(x)]=x
            if from_gt:
                ref=gt[i]['feat141']
                if gt.rows[i]['clip_id'] != m['clip_id']:
                    raise ValueError('GT event order mismatch')
                errors.append(float(np.abs(x[:,:140]-ref[:,:140]).max()))
                naive.append(float(np.abs(full[a:b,:140]-ref[:,:140]).max()))
                heights.append(float(np.abs(x[:,140]-ref[:,140]).max()))
                naive_heights.append(float(np.abs(full[a:b,140]-ref[:,140]).max()))
        if counter%100==0 or counter==len(groups):
            progress=dict(utc=utc(),completed_captions=counter,total_captions=len(groups),
                          elapsed_seconds=time.monotonic()-start)
            write_json(out/'progress.json',progress);print(json.dumps(progress),flush=True)
    dest=out/'bank.npz';tmp=out/'bank.tmp'
    with tmp.open('wb') as f:
        np.savez(f,sample_ids=np.asarray([m['clip_id'] for m in maps]),
                 lengths=np.asarray([m['n_frames'] for m in maps],np.int32),feat141=arr,
                 normalized=np.asarray(False),foundation_version=np.asarray(DATA_VERSION))
    os.replace(tmp,dest)
    check_bank(dest,{m['clip_id']:m['n_frames'] for m in maps})
    with (out/'mapping.jsonl').open('w') as f:
        for m in maps:f.write(json.dumps(m,ensure_ascii=False)+'\n')
    meta=dict(schema='eventweaver.d1.event_export.v1',utc=utc(),split=split,source=source,
        event_index_sha256=sha(F/f'datasets/event/{split}/clips.jsonl'),
        long_index_sha256=sha(F/f'datasets/long_sequence/{split}/index.jsonl'),
        n_fullseq=len(masters),n_events=len(maps),n_fullseq_without_events=len(masters)-len(groups),
        mapping_sha256=sha(out/'mapping.jsonl'),bank_sha256=sha(dest),
        all_event_ids_lengths_verified=True,source_sha256={**code,'eventweaver/evaluation/export_events.py':sha(Path(__file__))},
        timeline_policy='given reference parser/Judge windows; no generated-motion re-localization',
        crop_policy='frozen crop141: reset first delta/velocity, FK floor difference',
        dropped_events=0,seconds=time.monotonic()-start,generated_quality_verified=False)
    if from_gt:
        stats=lambda x:dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))
        meta['gt_control']=dict(n=len(errors),ch0_140=stats(errors),naive_ch0_140=stats(naive),
             height_corrected=stats(heights),height_naive=stats(naive_heights),
             naive_differs=int(np.count_nonzero(np.asarray(naive)>1e-5)),
             exact_ch0_140=int(np.count_nonzero(np.asarray(errors)==0)),
             note='Height remains the inherited neutral-FK approximation, not exact GT')
    write_json(out/'export_meta.json',meta)
    print(json.dumps(meta,ensure_ascii=False),flush=True)
    return meta


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=['val','test'],default='test')
    s=ap.add_mutually_exclusive_group(required=True)
    s.add_argument('--bank',type=Path);s.add_argument('--from-frozen-gt',action='store_true')
    ap.add_argument('--out-dir',type=Path,required=True)
    a=ap.parse_args();export(a.split,a.bank,a.out_dir,a.from_frozen_gt)
