#!/usr/bin/env python3
"""Rebuild the side / dirlr hard negatives of the event-level TMR training from the text-free annotation spec.

    python scripts/build_event_tmr_negatives.py --annotations <released annotations> [--data-root <data root>]

Each spec record names an anchor event clip and one space-separated token of its local_text to replace (token_index,
token_old -> token_new); the positive is the clip's local_text as restored by scripts/prepare_data.py. A record is kept
only if the restored local_text has token_old at token_index (with the parser version used for the paper every record
is kept; a newer parser may tokenise some events differently, and those negatives are dropped and counted).
Output: <data root>/inputs/event_tmr_negatives/{side,dirlr}_{train,mirror_train}.jsonl in the layout the training reads
(eventweaver.evaluation.event_tmr.train / slot_loss.load_anchor_map), plus SUMMARY.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eventweaver import paths  # noqa: E402

ARMS, SPLITS = ('side', 'dirlr'), ('train', 'mirror_train')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--annotations', type=Path, required=True)
    ap.add_argument('--data-root', type=Path, default=None, help='default $EVENTWEAVER_DATA_ROOT')
    a = ap.parse_args()
    dr = (a.data_root or paths.data_root()).resolve()
    spec = a.annotations.resolve() / 'event_tmr_negatives'
    out = dr / 'inputs' / 'event_tmr_negatives'
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for sp in SPLITS:
        text = {}
        for line in open(dr / 'datasets' / 'event' / sp / 'clips.jsonl'):
            r = json.loads(line)
            text[r['clip_id']] = r['local_text']
        for arm in ARMS:
            c = Counter(); rows = []
            for line in open(spec / f'{arm}_{sp}.jsonl'):
                s = json.loads(line)
                pos = text.get(s['source_event_id'])
                if pos is None:
                    raise KeyError(f"{s['source_event_id']} is not in {dr}/datasets/event/{sp}")
                tok = pos.split(' ')
                i = s['token_index']
                if i >= len(tok) or tok[i] != s['token_old']:
                    c['dropped_token_mismatch'] += 1
                    continue
                neg = tok[:i] + [s['token_new']] + tok[i + 1:]
                rows.append(dict(source_event_id=s['source_event_id'], usable=True, verb=s['verb'], edited_slot=s['edited_slot'],
                                 old_slot_value=s['old_slot_value'], new_slot_value=s['new_slot_value'],
                                 local_text_positive=pos, local_text_negative=' '.join(neg)))
                c['kept'] += 1
            (out / f'{arm}_{sp}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            summary[f'{arm}_{sp}'] = dict(c)
    (out / 'SUMMARY.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
