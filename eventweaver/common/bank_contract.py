"""Fail closed on missing, duplicated, mismatched or non-physical generated banks."""
from pathlib import Path
import numpy as np
from eventweaver.data.foundation import DATA_VERSION,F,event_rows,long_rows


def check_bank(path,expected):
    path=Path(path)
    if not path.is_file():raise FileNotFoundError(path)
    with np.load(path,allow_pickle=False) as z:
        ids=[str(x) for x in z['sample_ids']];lengths=z['lengths'];x=z['feat141']
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate bank sample IDs')
        if set(ids)!=set(expected):raise ValueError('Bank IDs do not match the frozen evaluation pool')
        if lengths.shape!=(len(ids),) or not np.issubdtype(lengths.dtype,np.integer):raise ValueError('Invalid lengths')
        if x.ndim!=3 or x.shape[0]!=len(ids) or x.shape[2]!=141 or x.dtype!=np.float32:raise ValueError('Expected padded float32 [N,T,141]')
        if 'foundation_version' in z and str(z['foundation_version'].item())!=DATA_VERSION:raise ValueError('Wrong foundation version')
        if 'normalized' in z and bool(z['normalized'].item()):raise ValueError('Bank must be in raw physical units')
        for i,s in enumerate(ids):
            n=int(lengths[i])
            if n!=expected[s] or not 0<n<=x.shape[1]:raise ValueError(f'Length mismatch: {s}')
            if not np.isfinite(x[i,:n]).all():raise ValueError(f'Nonfinite bank: {s}')
    return {'n':len(ids),'path':str(path.resolve())}


def banks_from_args(task,args):
    split=args[args.index('--split')+1] if '--split' in args else 'test'
    spec=[]
    if task in ('event_retrieval','event_slots'):
        for i,v in enumerate(args[:-1]):
            if v=='--arm':
                name,path=args[i+1].split('=',1)
                if name=='GT' or name in [n for n,_ in spec]:raise ValueError('Reserved or duplicate arm name')
                spec.append((name,path))
        expected={r['clip_id']:r['n_frames'] for r in event_rows(split)}
    elif task=='long_retrieval':
        if '--bank' in args:spec=[('generated',args[args.index('--bank')+1])]
        expected={r['sample_id']:r['length'] for r in long_rows(split)}
    else:return []
    return [dict(name=name,**check_bank(path,expected)) for name,path in spec]
