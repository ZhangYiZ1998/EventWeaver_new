#!/usr/bin/env python3
"""Per-event scores of a paired (caption-only, +EventWeaver) bank pair, for the subgroup analysis.

    python experiments/subgroups/export_per_event.py --gt --out-dir <dir>/GT
    python experiments/subgroups/export_per_event.py --base <caption-only bank.npz> --ew <+EventWeaver bank.npz> \\
        --out-dir <dir>/<backbone>_s<seed> [--check-event-tmr <eval dir> --check-direction <direction.json> \\
        --label base=<NAME> --label ew=<NAME>]

tmr.npz: for both event-TMR rulers (side_dirlr seed 0 / 1), the per-event R@1 hit and matching distance in the
         frozen 64-candidate test galleries (eval_a1_arms.per_event, the function behind R01_g64), keys
         <role>__<ruler>__hit / __dist (role = base / ew, or GT), plus clip_id.
dir.npz: the per-event verdict of the frozen whole-body direction rule (main thresholds), keys <role>, plus clip_id.
The optional checks require the per-event values to reproduce the aggregates that eventweaver.evaluation.event_tmr.
eval_generated and eventweaver.evaluation.direction.run wrote for the same banks (|err| <= 1e-9).
The two scorers run in separate processes (--part), as each sets its own data view.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def part_tmr(banks, out, with_gt):
    from eventweaver.evaluation.event_tmr import eval_generated as official
    from eventweaver.evaluation.event_tmr import hev_common as HC
    from eventweaver.evaluation.event_tmr.a1_slots_compat import legacy_slots
    from eventweaver.evaluation.event_tmr.train_event_eval141 import ClipSet, batches
    gt = ClipSet('test', HC.CLIPS)
    for r in gt.rows:
        r['slots'] = legacy_slots(r['slots'])
    pairs = {s: official.P.pair_up(gt.rows, official.P.eligible(gt.rows, s), s) for s in official.SLOTS}
    full = [g for g in batches(gt, 64, 3407) if len(g) == 64]
    official.check_frozen_inputs('test', pairs, full)
    nz = HC.normalizer()
    rulers = official.resolve_rulers(official.DEFAULT_RULERS)
    nb = {k: official.NormBank(official.E.BankSet(gt, p), nz) for k, p in banks.items()}
    res = {'clip_id': np.asarray([r['clip_id'] for r in gt.rows])}
    for ru in rulers:
        model, _ = HC.load_tmr(ru['path'])
        te = HC.encode_texts(model, gt.text)
        embs = {k: HC.encode_motions(model, b.feats()) for k, b in nb.items()}
        if with_gt:
            embs['GT'] = HC.encode_motions(model, HC.gt_feats(gt, nz))
        for k, me in embs.items():
            hit, dist = official.E.per_event(te, me, full)
            res[f'{k}__{ru["name"]}__hit'] = hit
            res[f'{k}__{ru["name"]}__dist'] = dist
    np.savez(out, **res)


def part_dir(banks, out, with_gt):
    from eventweaver import paths
    from eventweaver.evaluation.direction import eval_direction_banks as m
    m.configure(str(paths.data_root() / 'datasets/event'), '')
    rows = m.pool()
    res = {'clip_id': np.asarray([r['clip_id'] for r in rows])}
    if with_gt:
        res['GT'] = np.asarray([m.judge(r['gt'], r) for r in rows])
    for k, p in banks.items():
        with np.load(p) as z:
            ids = [str(x) for x in z['sample_ids']]
            if len(ids) != len(set(ids)):
                raise ValueError(f'{p}: duplicate sample ids')
            idx = {s: i for i, s in enumerate(ids)}
            arr, length = z['feat141'], z['lengths']
            v = []
            for r in rows:
                i = idx[r['clip_id']]
                if int(length[i]) != r['n_frames']:
                    raise ValueError(f"{p}: {r['clip_id']} length differs from the event clip")
                v.append(m.judge(np.asarray(arr[i, :int(length[i])], np.float64), r))
        res[k] = np.asarray(v)
    np.savez(out, **res)


def check(out_dir, tmr_dir, direction_json, labels):
    t = np.load(out_dir / 'tmr.npz'); d = np.load(out_dir / 'dir.npz')
    rep = {}
    for path in sorted(Path(tmr_dir).glob('eval_ruler_*.json')):
        ru = path.stem[len('eval_ruler_'):]
        pb = json.loads(path.read_text())['per_bank']
        for role, label in labels.items():
            got = float(np.nanmean(t[f'{role}__{ru}__hit']))
            rep[f'{role}.{ru}.R01_g64'] = dict(got=got, stored=pb[label]['R01_g64'], abs_err=abs(got - pb[label]['R01_g64']))
    rates = json.loads(Path(direction_json).read_text())['settings']['main']['rates']
    for role, label in labels.items():
        got = float((d[role] == 'agree').mean())
        rep[f'{role}.phys_agree'] = dict(got=got, stored=rates[label]['agree'], abs_err=abs(got - rates[label]['agree']))
    if len([k for k in rep if 'R01_g64' in k]) != 2 * len(labels):
        raise ValueError(f'{tmr_dir}: expected eval_ruler_*.json for both rulers')
    mx = max(v['abs_err'] for v in rep.values())
    (out_dir / 'CHECK.json').write_text(json.dumps(dict(max_abs_err=mx, items=rep), indent=1) + '\n')
    print('reproduction max |err| =', mx)
    if mx > 1e-9:
        raise SystemExit(f'per-event export does not reproduce the stored aggregates (max |err| {mx})')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--gt', action='store_true', help='score the ground-truth event clips instead of banks')
    ap.add_argument('--base', type=Path)
    ap.add_argument('--ew', type=Path)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--check-event-tmr', type=Path, help='eval_generated --out-dir of the same two banks')
    ap.add_argument('--check-direction', type=Path, help='direction.run --out json of the same two banks')
    ap.add_argument('--label', action='append', default=[], metavar='ROLE=NAME', help='arm names used in those outputs')
    ap.add_argument('--part', choices=['tmr', 'dir'], help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.gt == bool(a.base or a.ew) or (not a.gt and not (a.base and a.ew)):
        ap.error('give either --gt or both --base and --ew')
    banks = {} if a.gt else {'base': a.base.resolve(), 'ew': a.ew.resolve()}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.part == 'tmr':
        return part_tmr(banks, a.out_dir / 'tmr.npz', a.gt)
    if a.part == 'dir':
        return part_dir(banks, a.out_dir / 'dir.npz', a.gt)
    for part in ('tmr', 'dir'):
        subprocess.run([sys.executable, __file__, '--part', part, '--out-dir', str(a.out_dir)]
                       + (['--gt'] if a.gt else ['--base', str(banks['base']), '--ew', str(banks['ew'])]), check=True)
    if a.check_event_tmr or a.check_direction:
        if not (a.check_event_tmr and a.check_direction and not a.gt):
            ap.error('the check needs bank pairs, --check-event-tmr and --check-direction')
        labels = dict(x.split('=', 1) for x in a.label)
        if set(labels) != {'base', 'ew'}:
            ap.error('give --label base=NAME --label ew=NAME')
        check(a.out_dir, a.check_event_tmr, a.check_direction, labels)


if __name__ == '__main__':
    main()
