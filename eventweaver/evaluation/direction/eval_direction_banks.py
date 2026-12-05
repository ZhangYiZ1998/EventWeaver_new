"""Subset of the paper's eval_direction_banks.py used by the direction evaluation: VERD, CLIPS, configure, pool, judge."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from eventweaver.evaluation.direction import direction_rule as DR
from eventweaver.evaluation.direction import direction_scope as DS
from eventweaver.evaluation.event_tmr import e1_negative_census as C

VERD = ('agree', 'contradict', 'indeterminate')

CLIPS, BANKS = None, None          # set by configure()

def configure(clips: str, banks: str) -> None:
    global CLIPS, BANKS
    CLIPS, BANKS = clips, banks

def pool():
    d = Path(CLIPS) / 'test'   # configure(<data root>/datasets/event, '')
    cl = [json.loads(l) for l in open(d / 'clips.jsonl')]
    off = np.load(d / 'offsets.npy'); feat = np.load(d / 'feat141.npy', mmap_mode='r')
    out = []
    for i, c in enumerate(cl):
        v = (c['slots'] or {}).get('direction'); t = c['local_text'] or ''
        if c.get('window_kind') == 'flat_hull':          # whole-sequence windows are not direction-evaluated (older libraries lack the field)
            continue
        if v not in DR.SUPPORTED or DS.route(c['verb'], v, t)[0] != 'whole':
            continue
        if not re.search(C.WORDS[v], t, re.I) or C.MIX.search(t) or re.search(C.WORDS[C.OPP[v]], t, re.I):
            continue
        # events whose text has only `back` (P8) leave the evaluation pool: the rule cannot judge them by design,
        # GT and all arms are "insufficient", so they carry no comparison information and would only dilute the rates.
        if v == 'backward' and DR.BACK_ONLY.search(t) and not DR.BACKWARD.search(t):
            continue
        out.append({'clip_id': c['clip_id'], 'motion': c['sample_id'], 'verb': c['verb'], 'val': v, 'text': t,
                    'n_frames': int(c['n_frames']), 'dir_clean': (c.get('dir_clean') or {}).get('status'), 'gt': np.asarray(feat[int(off[i, 0]):int(off[i, 1])], np.float64)})
    DS.assert_direction_eval_scope([(r['verb'], r['val']) for r in out])     # evaluation gate (must not raise)
    return out

def judge(f, r, trans=DR.TRANS_MIN_M, turn=DR.TURN_MIN_DEG, vert=DR.VERT_MIN_M):
    return DR.evaluate(f, r['val'], text=r['text'], trans_min=trans, turn_min=turn, vert_min=vert)['verdict']
