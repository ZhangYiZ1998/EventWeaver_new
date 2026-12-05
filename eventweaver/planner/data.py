"""Data: long-sequence rows + the parser's events + (training / evaluation only) the frozen Judge's semantic windows.

- Event set: all parser events of the row whose head is in the +EventWeaver training vocabulary (heads of the training clips), in text order,
  whether or not they were localised on the GT motion (caption-only keeps every such event).
- Target window: the semantic window of clips.jsonl with the same master_key and event_idx, converted as in adapt_event
  (intersected with the caption interval, made local and half-open); None if there is none (no loss).
- The inference entry uses only rows after `strip_targets`; the target fields do not exist there (checked).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from eventweaver import paths as _paths

F = _paths.data_root()
PARSER_EVENTS = F / 'inputs/text_events/events.jsonl'   # output of the semantic event parser (see docs/DATA.md)
PART4 = ('spine', 'lhand', 'rhand', 'lower')
REL = (None, 'then', 'seq', 'parallel', 'after', 'before')   # other values -> 'other'
LEVEL_MAX = 3                                                  # None->0, 0..2->1..3, >=3->4


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def jsonl(p):
    with open(p) as f:
        return [json.loads(s) for s in f]


def head_vocab():
    return sorted({r['head'] for r in jsonl(F / 'datasets/event/train/clips.jsonl')})


def parser_records():
    return {r['record_id']: r for r in jsonl(PARSER_EVENTS)}


def local_window(clip, master):
    """The same conversion as eventweaver/backbones/part_latent/event_fusion/data.py:adapt_event."""
    w0, w1 = clip['window']
    a, z = max(w0, master['start']), min(w1 + 1, master['end'])
    if not a < z:
        raise ValueError(f'empty window {clip["clip_id"]}')
    return a - master['start'], z - master['start']


def build_rows(split, vocab, parser=None):
    """List of non-mirrored rows; each row's events hold in-vocabulary events only, target=(s,e) or None."""
    parser = parser if parser is not None else parser_records()
    vset = set(vocab)
    masters = [r for r in jsonl(F / f'datasets/long_sequence/{split}/index.jsonl') if not r['mirror']]
    by_key = {r['sample_id']: r for r in masters}
    clips = {}
    for c in jsonl(F / f'datasets/event/{split}/clips.jsonl'):
        if c['master_key'] in by_key:
            clips[(c['master_key'], c['event_idx'])] = c
    rows, n_sup, n_ev = [], 0, 0
    for m in masters:
        p = parser[m['record_id']]
        if p['caption'] != m['caption'] or len(p['events']) != len(m['events'] or []):
            raise ValueError(f'parser record does not match the long-sequence row {m["sample_id"]}')
        evs = []
        for i, (ie, pe) in enumerate(zip(m['events'] or [], p['events'])):
            if ie['local_text'] != pe['local_text']:
                raise ValueError(f'event order does not match {m["sample_id"]}#{i}')
            if ie['head'] not in vset:
                continue
            c = clips.get((m['sample_id'], i))
            tgt = None
            if c is not None:
                if c['head'] != ie['head'] or c['local_text'] != ie['local_text'] or c['parts_hint'] != pe['parts_hint']:
                    raise ValueError(f'clip does not match the parser event {c["clip_id"]}')
                tgt = local_window(c, m)
            evs.append(dict(event_idx=i, head=ie['head'], verb=ie['verb'], local_text=ie['local_text'],
                            rel=ie.get('rel'), level=ie.get('level'), parts_hint=list(pe['parts_hint'] or []),
                            is_parallel=bool(pe.get('is_parallel')), target=tgt))
            n_ev += 1; n_sup += tgt is not None
        rows.append(dict(sample_id=m['sample_id'], record_id=m['record_id'], caption=m['caption'],
                         T=int(m['length']), source_group_id=m['source_group_id'], events=evs))
    oov = sum(c['head'] not in vset for c in clips.values())
    if n_sup != len(clips) - oov:   # every in-vocabulary GT window must land on an event; no supervision is dropped silently
        raise ValueError(f'{split}: {n_sup} supervised != {len(clips) - oov} in-vocabulary clips')
    return rows, dict(split=split, rows=len(rows), events=n_ev, supervised=n_sup, clips_head_not_in_vocab=oov,
                      rows_with_events=sum(bool(r['events']) for r in rows), clips_in_split=len(clips))


def strip_targets(rows):
    """Inference view: deep copy with the target field removed."""
    return [dict({k: v for k, v in r.items() if k != 'events'},
                 events=[{k: v for k, v in e.items() if k != 'target'} for e in r['events']]) for r in rows]


def rel_id(rel):
    return REL.index(rel) if rel in REL else len(REL)


def level_id(level):
    return 0 if level is None else 1 + min(int(level), LEVEL_MAX)


class TextVectors:
    """The same frozen DistilBERT cache as +EventWeaver (inputs/long_text_cache), token mean (with CLS/SEP, as FusionDataset.pooled)."""

    def __init__(self):
        idx_path = F / 'inputs/long_text_cache/token_embeddings/distilbert-base-uncased_index.json'
        d = F / 'inputs/long_text_cache/token_embeddings'
        self.index = json.loads(idx_path.read_text())
        self.emb = np.load(d / 'distilbert-base-uncased.npy', mmap_mode='r')
        self.slices = np.load(d / 'distilbert-base-uncased_slice.npy')
        self.identity = dict(index_sha256=sha_file(idx_path), slice_sha256=sha_file(d / 'distilbert-base-uncased_slice.npy'))

    def pooled(self, texts):
        out = np.zeros((len(texts), self.emb.shape[1]), np.float32)
        for j, t in enumerate(texts):
            a, b = (int(v) for v in self.slices[self.index[t]])   # a missing text raises KeyError
            out[j] = np.asarray(self.emb[a:b], np.float32).mean(0)
        return out


def featurize(rows, vocab, tv):
    """Pack into fixed-size arrays (no target). Event text vectors are deduplicated into a table and indexed."""
    hid = {h: i for i, h in enumerate(vocab)}
    E = max([len(r['events']) for r in rows] + [1])
    N = len(rows)
    caps = tv.pooled([r['caption'] for r in rows])
    texts = sorted({e['local_text'] for r in rows for e in r['events']})
    tpos = {t: i for i, t in enumerate(texts)}
    table = tv.pooled(texts) if texts else np.zeros((1, 768), np.float32)
    ev_idx = np.zeros((N, E), np.int64)
    cat = np.zeros((N, E, 4), np.int64)        # head, rel, level, order
    parts = np.zeros((N, E, 5), np.float32)    # 4 parts + is_parallel
    valid = np.zeros((N, E), bool)
    T = np.array([r['T'] for r in rows], np.int64)
    n_ev = np.array([len(r['events']) for r in rows], np.int64)
    for i, r in enumerate(rows):
        for j, e in enumerate(r['events']):
            ev_idx[i, j] = tpos[e['local_text']]
            cat[i, j] = (hid[e['head']], rel_id(e['rel']), level_id(e['level']), j)
            parts[i, j, :4] = [p in e['parts_hint'] for p in PART4]
            parts[i, j, 4] = e['is_parallel']
            valid[i, j] = True
    return dict(cap=caps, ev_idx=ev_idx, table=table, cat=cat, parts=parts, valid=valid, T=T, n_ev=n_ev)


def targets(rows, E):
    """(N,E,2) half-open frame windows and the supervision mask; called on training / evaluation paths only."""
    N = len(rows)
    win = np.zeros((N, E, 2), np.int64)
    sup = np.zeros((N, E), bool)
    for i, r in enumerate(rows):
        for j, e in enumerate(r['events']):
            if e.get('target') is not None:
                win[i, j] = e['target']; sup[i, j] = True
    return win, sup
