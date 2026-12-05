#!/usr/bin/env python3
"""EventWeaver events -> FrankenMotion's eight local channels (FrankenStein annotation layout, clip time), the input of
label_adapter.py --labels eventweaver.

Inputs: the unmerged events of EventGeter's eventgeter/extraction/cli.py events (window = inclusive frame indices at 30 fps within
the clip) and the parser export of the same captions (parts_hint, local_text), matched by record_id.
- window [s, e] -> seconds [s/30, (e+1)/30), clipped to the clip end.
- parts: parts_hint is the text side's left / right and FrankenStein is anatomical, so lhand -> left_arm, rhand ->
  right_arm, lower -> both legs, lleg / rleg -> that leg, spine -> spine; head / trajectory have no source (the adapter
  fills unknown); an event with empty parts_hint goes to the action channel only.
- overlaps on one channel: overlap_compose.compose (tau = 0.5 s, rho = 1/3); its registry is kept.
- events without a window and end-state events do not enter a channel (counted).
The sequence_caption entry written here is a placeholder (the adapter takes the official one).
Checks (exit 1): B1 every events record matches an export record (record_id) with the same number of events and
sample_id = motion_id; B2 every sample is in the 141D index, at most once; B3 (--require-all) no sample missing;
B4 all times within [0, T/30].
usage: python -m experiments.frankenmotion_substitution.labels --events EV.jsonl --export EXPORT.jsonl --out X.json
       [--data141 DIR] [--require-all]"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from experiments.frankenmotion_substitution import overlap_compose as OC
from experiments.frankenmotion_substitution import paths

CHANNELS = ['action', 'trajectory', 'spine', 'head', 'left_arm', 'right_arm', 'left_leg', 'right_leg']
PART_TO_CH = {'spine': ['spine'], 'lhand': ['left_arm'], 'rhand': ['right_arm'], 'lower': ['left_leg', 'right_leg'],
              'lleg': ['left_leg'], 'rleg': ['right_leg']}
FPS = 30.0


def compile_sample(ev_line, export_record, end_s, caption):
    evs, skipped = [], {'no_window': 0, 'end_state': 0, 'unknown_part': []}
    exp_events = export_record['events']
    assert len(exp_events) == len(ev_line['result']['events']), 'parser export and extracted events differ in number'
    for i, e in enumerate(ev_line['result']['events']):
        if e.get('end_state'):
            skipped['end_state'] += 1; continue
        if not e.get('window'):
            skipped['no_window'] += 1; continue
        s, t = e['window'][0] / FPS, min(end_s, (e['window'][1] + 1) / FPS)
        ph = exp_events[i]['parts_hint']
        bad = [p for p in ph if p not in PART_TO_CH]
        if bad:
            skipped['unknown_part'].append(bad)
        evs.append({'start': s, 'end': t, 'part': [p for p in ph if p in PART_TO_CH], 'text': exp_events[i]['local_text']})
    segs, reg = OC.compose(evs, PART_TO_CH, include_action=True) if evs else ({}, {})
    anns = [{'text': caption, 'start': 0.0, 'end': end_s, 'bodypart': 'sequence_caption', 'source': 'caption_label'}]
    for ch in CHANNELS:
        for g in segs.get(ch, []):
            anns.append({'text': g['text'], 'start': g['start'], 'end': g['end'], 'bodypart': ch, 'source': 'eventweaver_auto',
                         'event_ids': g['events']})
    return anns, reg, skipped


def coverage(anns, end_s):
    cov = {}
    for ch in CHANNELS:
        iv = sorted((a['start'], a['end']) for a in anns if a['bodypart'] == ch and a['text'] != 'unknown')
        tot, cur = 0.0, None
        for s, e in iv:
            s, e = max(0.0, s), min(end_s, e)
            if e <= s:
                continue
            if cur is None or s > cur[1]:
                if cur: tot += cur[1] - cur[0]
                cur = [s, e]
            else:
                cur[1] = max(cur[1], e)
        if cur: tot += cur[1] - cur[0]
        cov[ch] = tot / end_s if end_s > 0 else 0.0
    return cov


def frames_index(d141):
    out = {}
    for s in ('train', 'val', 'test'):
        for l in open(d141 / s / 'index.jsonl'):
            m = json.loads(l); out[m['keyid']] = m['frames']
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--events', required=True); ap.add_argument('--export', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--data141', type=Path, default=None, help='default: $EVENTWEAVER_FM_WORK/data141')
    ap.add_argument('--require-all', action='store_true')
    a = ap.parse_args()
    A = paths.annotations()
    T = frames_index(a.data141 or paths.work_dir() / 'data141')
    exp = {r['record_id']: r for r in map(json.loads, open(a.export))}
    out, seen, fails = {}, Counter(), Counter()
    cov_sum, n_cov, reg_cnt, skip_cnt = Counter(), 0, Counter(), Counter()
    for ev in map(json.loads, open(a.events)):
        rid, k = ev['record_id'], ev['sample_id']
        r = exp[rid]                                                  # B1: a missing record raises KeyError
        if r['motion_id'] != k:
            fails['B1_sample_id'] += 1
        if k not in T:
            fails['B2_unknown_sample'] += 1; continue
        seen[k] += 1
        end_s = T[k] / FPS
        anns, reg, skipped = compile_sample(ev, r, end_s, A[k]['caption_label'])
        for an in anns:
            if not (0.0 <= an['start'] <= an['end'] <= end_s + 1e-9):
                fails['B4_time'] += 1
        out[k] = {'annotations': anns, 'registry': reg, 'skipped': skipped}
        cv = coverage(anns, end_s)
        cov_sum.update(cv); n_cov += 1
        for it in reg or []:
            reg_cnt[it['kind']] += 1
        skip_cnt['no_window'] += skipped['no_window']; skip_cnt['end_state'] += skipped['end_state']
        skip_cnt['unknown_part_events'] += len(skipped['unknown_part'])
    fails['B2_duplicate_sample'] = sum(1 for v in seen.values() if v > 1)
    missing = sorted(set(T) - set(out))
    if a.require_all and missing:
        fails['B3_missing'] = len(missing)
    rep = {'n_out': len(out), 'n_missing': len(missing), 'missing_examples': missing[:10],
           'coverage_mean': {ch: round(v / max(n_cov, 1), 4) for ch, v in cov_sum.items()},
           'overlap_registry': dict(reg_cnt), 'skipped': dict(skip_cnt), 'fails': {k: v for k, v in fails.items()}}
    rep['all_ok'] = all(v == 0 for v in fails.values())
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
    Path(a.out).with_suffix('.report.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: rep[k] for k in ('n_out', 'n_missing', 'fails', 'all_ok')}, ensure_ascii=False))
    return 0 if rep['all_ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
