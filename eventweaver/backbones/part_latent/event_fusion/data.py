"""Read-only Event annotation join onto every existing FullSeq training row."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
import numpy as np
import torch

from eventweaver.backbones.part_latent import baseline as base
from eventweaver.fusion.conditions import EventCondition, compile_conditions, map_parts


def adapt_event(row, master):
    if row['master_key'] != master['sample_id'] or row['motion_source_id'] != master['motion']:
        raise ValueError('Event and Caption must refer to the SAME physical Motion')
    original = row['window']
    if (not isinstance(original, list) or len(original) != 2
            or any(not isinstance(v, int) or isinstance(v, bool) for v in original)
            or original[0] > original[1]):
        raise ValueError('Frozen window must be an inclusive integer interval')
    # Use semantic window, not the 4-frame-rounded training clip. Intersect only
    # with the common Caption crop; never silently extend an event into a gap.
    a, z = max(original[0], master['start']), min(original[1] + 1, master['end'])
    if a >= z:
        raise ValueError('Event window has no overlap with its Caption crop')
    parts, unsupported = map_parts(row.get('parts_hint') or [], space='judge_internal')
    provenance = {
        'source_event_id': row['source_event_id'], 'master_key': row['master_key'],
        'motion_source_id': row['motion_source_id'], 'verb': row['verb'], 'head': row['head'],
        'slots': row.get('slots', {}), 'relation': row.get('rel'),
        'event_idx': row['event_idx'] if 'event_idx' in row else None,
        'parser_confidence': None, 'judge_pooled': row.get('pooled'),
        'order_unresolved': row.get('order_unresolved'), 'merge_group': row.get('merge_group'),
        'window_inclusive_source': original, 'clip_half_open_source': row['clip_half_open'],
        'caption_crop_half_open': [master['start'], master['end']],
        'window_clipped_to_caption': [a, z] != [original[0], original[1] + 1],
        'parts_hint': row.get('parts_hint'), 'unsupported_parts': list(unsupported),
        'part_source': 'legacy_judge_parts_hint', 'part_space': 'judge_internal',
        'condition_origin': 'Oracle/GT-derived Condition',
        'text_source': 'frozen_parser_local_text', 'slot_source': 'frozen_parser_slots',
        'time_source': 'frozen_J141V3_D5ESC2_reference_motion',
        'low_confidence': row.get('low_confidence'),
        'verb_reliability': row.get('verb_reliability'), 'dir_clean': row.get('dir_clean'),
        'direction_fix': row.get('direction_fix'), 'source_dir_clean': row.get('source_dir_clean'),
    }
    return EventCondition(row['clip_id'], a - master['start'], z - master['start'], parts,
                          row['local_text'], provenance)


class FusionDataset(base.BaselineDataset):
    def __init__(self, unit, split, cache, overfit_n=0):
        if unit != 'fullseq':
            raise ValueError('D1 trains full sequences, not event crops')
        super().__init__(unit, split, cache, overfit_n)
        masters = {r['sample_id']: r for r in self.raw.rows}
        self.events = {r['key']: [] for r in self.rows}
        self.coverage = Counter(samples=len(self.rows))
        all_ids = set()
        for sp in ([split, 'mirror_train'] if split == 'train' else [split]):
            for row in map(json.loads, (base.F/f'datasets/event/{sp}/clips.jsonl').open()):
                if row['master_key'] not in masters:
                    raise ValueError('Event annotation references another split or missing Caption')
                if row['clip_id'] in all_ids:
                    raise ValueError('Duplicate source event_id')
                all_ids.add(row['clip_id'])
                if row['master_key'] not in self.events:
                    continue
                event = adapt_event(row, masters[row['master_key']])
                self.events[row['master_key']].append(event)
                self.coverage.update(events=1, windows_clipped=int(event.provenance['window_clipped_to_caption']),
                                     events_without_parts=int(not event.parts),
                                     events_with_slots=int(bool(event.provenance['slots'])))
                if event.provenance['unsupported_parts']:
                    self.coverage['events_with_unsupported_parts'] += 1
        texts = sorted({e.text for row in self.events.values() for e in row})
        self.event_text_rows = dict(zip(texts, cache.rows_for(texts)))
        self.coverage['samples_without_events'] = sum(not row for row in self.events.values())
        self.coverage['samples_without_part_condition'] = sum(not any(e.parts for e in row) for row in self.events.values())
        self.coverage['caption_text_events'] = sum(len(masters[key].get('events', [])) for key in self.events)

    @lru_cache(maxsize=4096)
    def pooled(self, text):
        # Includes the same CLS/SEP tokens as the existing frozen cache/B1 pool;
        # no runtime downloads, empty-vector fallback or cache modification.
        return self.cache.emb_row(self.event_text_rows[text]).mean(0)

    def __getitem__(self, i):
        item = super().__getitem__(i)
        events = self.events[item['sample_id']]
        item['events'] = events
        vectors = np.stack([self.pooled(e.text) for e in events]) if events else np.zeros((0, 768), np.float32)
        item['event_vectors'] = torch.from_numpy(vectors.copy())
        return item


def collate(items, contract):
    batch = base.collate(items, contract)
    aligned = compile_conditions([it['events'] for it in items], [it['event_vectors'] for it in items],
                                 [it['length'] for it in items], batch['t_pad'])
    if not torch.equal(aligned['valid'].sum(1), batch['valid_latents']):
        raise ValueError('Event compiler and B0 disagree on effective Motion length')
    batch['aligned_events'] = aligned
    return batch
