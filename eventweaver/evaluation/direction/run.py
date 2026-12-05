#!/usr/bin/env python3
"""Frozen v2.3 whole-body direction rules on paired paper event banks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from eventweaver.data.foundation import DATA_VERSION,F,event_rows
from eventweaver.evaluation.direction import direction_rule as DR,direction_scope as DS
from eventweaver.evaluation.direction import eval_direction_banks as m

CONFIGS=Path(__file__).resolve().parent/'configs'


def check_frozen_rule():
    """The rule's semantics (thresholds, sensitivity, sign conventions, verb sets) must equal the frozen v2.3 rule."""
    ref=json.loads((CONFIGS/'FROZEN_DIRECTION_RULE.json').read_text())
    got={'thresholds':{'trans_min_m':DR.TRANS_MIN_M,'turn_min_deg':DR.TURN_MIN_DEG,'vert_min_m':DR.VERT_MIN_M,
                       'angle_agree_deg':DR.ANGLE_AGREE_DEG,'angle_contra_deg':DR.ANGLE_CONTRA_DEG},
         'sensitivity':DR.SENSITIVITY,'expect_turn_sign':DR.EXPECT_TURN_SIGN,'left_is_own_right':DR.LEFT_IS_OWN_RIGHT,
         'facing_sign':DR.FACING_SIGN,'limb_direction_suspended':DS.LIMB_DIRECTION_SUSPENDED,
         'vertical_eval_verbs':sorted(DS.VERTICAL_EVAL_VERBS),'whole_verbs':sorted(DS.WHOLE),'posture_verbs':sorted(DS.POSTURE)}
    got=json.loads(json.dumps(got))
    bad=[k for k in got if got[k]!=ref[k]]
    if bad:raise RuntimeError(f'direction rule differs from the frozen {ref["version"]}: {bad}')
    return ref


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',action='append',required=True,help='NAME=bank.npz; repeat a name for repeated generation')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.resolve().is_relative_to(F):raise ValueError('Write outputs outside the foundation')
    frozen=check_frozen_rule()
    m.configure(str(F/'datasets/event'),'')
    rows=m.pool();by={r['clip_id']:r for r in event_rows('test')}
    groups=np.asarray([by[r['clip_id']]['source_group_id'] for r in rows])
    banks={}
    for s in a.arm:
        name,path=s.split('=',1);banks.setdefault(name,[]).append(Path(path))
    settings={'main':{}}
    for k,(lo,hi) in m.DR.SENSITIVITY.items():
        settings[k+'=low']={k.replace('_min',''):lo};settings[k+'=high']={k.replace('_min',''):hi}
    result={'version':frozen['version'],'pool':len(rows),'scope':'whole only; limb suspended',
            'foundation':DATA_VERSION,'n_generation_runs':{k:len(v) for k,v in banks.items()},'settings':{}}
    if not rows:raise ValueError('No direction-evaluable events')
    from eventweaver.evaluation.event_tmr.eval_a1_arms import boot
    from eventweaver.common.bank_contract import check_bank
    from eventweaver.paths import file_sha256 as sha
    result['bank_sha256']={str(p):sha(p) for paths in banks.values() for p in paths}
    for paths in banks.values():
        for path in paths:check_bank(path,{k:r['n_frames'] for k,r in by.items()})
    for setting,kw in settings.items():
        gt=np.asarray([m.judge(r['gt'],r,**kw) for r in rows]);vs={'GT':gt[None,:]}
        for name,paths in banks.items():
            run=[]
            for path in paths:
                with np.load(path) as z:
                    ids=[str(x) for x in z['sample_ids']]
                    if len(ids)!=len(set(ids)):raise ValueError('Duplicate bank ids')
                    idx={s:i for i,s in enumerate(ids)};arr=z['feat141'];length=z['lengths']
                    if set(idx)!=set(by):raise ValueError('Direction bank must match the entire paper test set')
                    vv=[]
                    for r in rows:
                        i=idx[r['clip_id']]
                        if int(length[i])!=r['n_frames']:raise ValueError('Bank/GT length mismatch')
                        vv.append(m.judge(np.asarray(arr[i,:int(length[i])],np.float64),r,**kw))
                    run.append(vv)
            vs[name]=np.asarray(run)
        out={};agree={name:(v=='agree').mean(0) for name,v in vs.items()}
        for name,v in vs.items():
            out[name]={k:float((v==k).mean()) for k in m.VERD}
            mask=gt=='agree';out[name]['gt_confirmed_n']=int(mask.sum())
            out[name]['agree_on_gt_confirmed']=float(agree[name][mask].mean()) if mask.any() else None
        names=list(banks);comparisons={}
        for i,b in enumerate(names):
            for c in ['GT']+names[:i]:comparisons[b+'_minus_'+c]=boot(agree[b]-agree[c],groups,2000,3407)
        result['settings'][setting]={'rates':out,'paired_agree':comparisons}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result['settings']['main'],ensure_ascii=False))


if __name__=='__main__':main()
