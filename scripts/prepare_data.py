#!/usr/bin/env python3
"""Build the EventWeaver data root ($EVENTWEAVER_DATA_ROOT) from the released text-free annotations, your own
HumanML3D copy and your parser output.

    python scripts/prepare_data.py assemble --annotations <released annotations> --texts <HumanML3D>/texts \\
        --text-events <data root>/inputs/text_events/events.jsonl [--motion16 <motion16 dir>] [--out <data root>]

Inputs
  annotations  the released annotation package (long-sequence samples, event clips, evaluation inputs, splits, Judge
               training labels in judge_train/, copied as is). Every
               field derived from HumanML3D captions is stored as null and restored here.
  texts        HumanML3D texts/ (one <id>.txt per motion, '#'-separated lines; mirrored motions are the M<id>.txt files).
  text-events  output of EventGeter's scripts/parse_texts.py on the same texts/.
  motion16     per-motion motion16 arrays (EventGeter's scripts/build_motion16.py; default $EVENTWEAVER_MOTION16).

What is restored
  - long-sequence captions: line k of texts/<id>.txt for record humanml3d:v1:<id>:l<k> (text before the first '#').
  - event texts and slots: the parser events of the same caption line. The annotation's events are aligned with your
    parser's events by verb sequence; aligned events take your parser's local_text (and, for event clips, its slots).
    With the parser version used for the paper every event aligns; a newer parser may split or name a few events
    differently, and such events keep their annotated verb as text (and no slots). ASSEMBLY.json counts them.
  - 141-D motion features: cropped from motion16 first, then converted (motion16_to_141d), for every long-sequence
    shard row and every event clip.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import functools
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eventweaver import paths as _paths  # noqa: E402

LONG_SPLITS = ('train', 'val', 'test')
EVENT_SPLITS = ('train', 'mirror_train', 'val', 'test')


def read_jl(p):
    with Path(p).open() as f:
        return [json.loads(s) for s in f if s.strip()]


def write_jl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


class Captions:
    def __init__(self, texts_dir):
        self.dir, self.cache = Path(texts_dir), {}

    def __call__(self, record_id):
        _, _, mid, line = record_id.split(':')
        if mid not in self.cache:
            p = self.dir / f'{mid}.txt'
            if not p.is_file():
                raise FileNotFoundError(f'{p} (needed for {record_id})')
            self.cache[mid] = p.read_text().splitlines()
        k = int(line[1:])
        return self.cache[mid][k].split('#')[0]


def align(ann_verbs, new_verbs):
    """Map annotation event index -> parser event index for events whose verbs align (verb-sequence alignment)."""
    if ann_verbs == new_verbs:
        return {i: i for i in range(len(ann_verbs))}
    m = {}
    for block in difflib.SequenceMatcher(a=ann_verbs, b=new_verbs, autojunk=False).get_matching_blocks():
        for t in range(block.size):
            m[block.a + t] = block.b + t
    return m


def assemble(a):
    from eventweaver.motion.feat141 import mirror_141d, motion16_to_141d
    A, out = a.annotations.resolve(), a.out.resolve()
    m16 = (a.motion16 or _paths.motion16_dir()).resolve()
    if (out / 'datasets').exists():
        raise SystemExit(f'{out}/datasets already exists; assemble into a fresh data root')
    caption = Captions(a.texts)
    parsed = {r['record_id']: r['events'] for r in read_jl(a.text_events)}
    stats = collections.Counter()
    misaligned = []

    @functools.lru_cache(maxsize=64)
    def motion(mid):
        return np.load(m16 / f'{mid}.npy', mmap_mode='r')

    maps = {}

    def record_map(record_id, ann_verbs):
        if record_id not in maps:
            new = parsed.get(record_id)
            if new is None:
                raise KeyError(f'{record_id} is missing from the parser output {a.text_events}')
            maps[record_id] = (align(ann_verbs, [e['verb'] for e in new]), new)
        return maps[record_id]

    # long-sequence samples
    shard_rows = collections.defaultdict(list)
    for sp in LONG_SPLITS:
        for name in ('index.jsonl', 'train_frame_disjoint.jsonl'):
            rows = read_jl(A / f'long_sequence/{sp}/{name}')
            for r in rows:
                r['caption'] = caption(r['record_id'])
                m, new = record_map(r['record_id'], [e['verb'] for e in r['events']])
                for i, e in enumerate(r['events']):
                    j = m.get(i)
                    if j is not None:
                        e['local_text'] = new[j]['local_text']
                    else:
                        e['local_text'] = e['verb']
                if name == 'index.jsonl':
                    lost = [i for i in range(len(r['events'])) if i not in m]
                    stats['long_events'] += len(r['events']); stats['long_events_fallback'] += len(lost)
                    if lost and len(misaligned) < 200:
                        misaligned.append(dict(record_id=r['record_id'], annotated=[e['verb'] for e in r['events']],
                                               parsed=[e['verb'] for e in new]))
                    shard_rows[r['source_shard']].append(r)
            write_jl(out / f'datasets/long_sequence/{sp}/{name}', rows)
    for shard, rows in sorted(shard_rows.items()):
        rows.sort(key=lambda r: r['source_row'])
        if [r['source_row'] for r in rows] != list(range(len(rows))):
            raise ValueError(f'shard {shard}: rows are not 0..n-1')
        lens = np.array([r['end'] - r['start'] for r in rows], dtype=np.int64)
        end = np.cumsum(lens); off = np.stack((end - lens, end), axis=1)
        d = out / 'datasets/long_sequence/shards' / shard; d.mkdir(parents=True)
        arr = np.lib.format.open_memmap(d / 'feat141.npy', mode='w+', dtype=np.float32, shape=(int(end[-1]), 141))
        for r, (s, e) in zip(rows, off):
            arr[s:e] = motion16_to_141d(np.asarray(motion(r['motion'])[r['start']:r['end']]))
        arr.flush(); del arr
        np.save(d / 'offsets.npy', off)
        stats[f'shard_rows/{shard}'] = len(rows)
    # event clips
    for sp in EVENT_SPLITS:
        rows = read_jl(A / f'event/{sp}/clips.jsonl')
        for c in rows:
            if c['record_id'] in maps:
                m, new = maps[c['record_id']]
            else:   # caption line not among the long-sequence samples: position-aligned, checked by verb below
                new = parsed.get(c['record_id'])
                if new is None:
                    raise KeyError(f"{c['record_id']} is missing from the parser output {a.text_events}")
                m = {c['event_idx']: c['event_idx']} if c['event_idx'] < len(new) else {}
                stats['clip_record_not_in_long'] += 1
            j = m.get(c['event_idx'])
            if j is not None and new[j]['verb'] == c['verb']:
                c['local_text'], c['slots'] = new[j]['local_text'], new[j].get('slots')
            else:
                c['local_text'], c['slots'] = c['verb'], {}
                stats['clip_fallback'] += 1
            stats['clips'] += 1
        lens = np.array([c['n_frames'] for c in rows], dtype=np.int64)
        end = np.cumsum(lens); off = np.stack((end - lens, end), axis=1)
        d = out / 'datasets/event' / sp; d.mkdir(parents=True)
        arr = np.lib.format.open_memmap(d / 'feat141.npy', mode='w+', dtype=np.float32, shape=(int(end[-1]), 141))
        for c, (s, e) in zip(rows, off):
            x0, x1 = c['clip_half_open']
            own = c['record_id'].split(':')[2]
            if c['feature_source'] == 'legacy_event_same_master' and c['motion_source_id'] != own:
                # direction-corrected clip kept from the paper's event build: the caption's own motion, converted, then
                # mirrored in 141-D (mirror_141d), not the mirrored motion file converted
                arr[s:e] = mirror_141d(motion16_to_141d(np.asarray(motion(own)[x0:x1])))
                stats['clips_feature_mirrored'] += 1
            else:
                arr[s:e] = motion16_to_141d(np.asarray(motion(c['motion_source_id'])[x0:x1]))
        arr.flush(); del arr
        np.save(d / 'offsets.npy', off)
        write_jl(d / 'clips.jsonl', rows)
        shutil.copyfile(A / f'event/{sp}/excluded.jsonl', d / 'excluded.jsonl')
    for sub in ('evaluation_inputs', 'splits', 'judge_train'):
        shutil.copytree(A / sub, out / sub)
    te = out / 'inputs/text_events'; te.mkdir(parents=True, exist_ok=True)
    if Path(a.text_events).resolve() != (te / 'events.jsonl').resolve():
        shutil.copyfile(a.text_events, te / 'events.jsonl')
    texts = sorted({r['caption'] for sp in LONG_SPLITS for r in read_jl(out / f'datasets/long_sequence/{sp}/index.jsonl')}
                   | {e['local_text'] for sp in LONG_SPLITS for r in read_jl(out / f'datasets/long_sequence/{sp}/index.jsonl')
                      for e in r['events']})
    tc = out / 'inputs/long_text_cache'; tc.mkdir(parents=True, exist_ok=True)
    (tc / 'texts.txt').write_text('\n'.join(texts) + '\n')
    report = dict(annotations=str(A), texts=str(Path(a.texts).resolve()), motion16=str(m16),
                  text_events=str(Path(a.text_events).resolve()), text_events_sha256=sha(a.text_events),
                  counts=dict(stats), n_cache_texts=len(texts), misaligned_records_sample=misaligned)
    (out / 'ASSEMBLY.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(dict(out=str(out), **{k: v for k, v in stats.items() if not k.startswith('shard_rows/')}, n_cache_texts=len(texts))))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('assemble')
    s.add_argument('--annotations', type=Path, required=True)
    s.add_argument('--texts', type=Path, required=True)
    s.add_argument('--text-events', type=Path, required=True)
    s.add_argument('--motion16', type=Path, default=None)
    s.add_argument('--out', type=Path, default=_paths.data_root())
    a = ap.parse_args(argv)
    return assemble(a)


if __name__ == '__main__':
    raise SystemExit(main())
