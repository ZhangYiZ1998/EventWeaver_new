"""Slot loss of the event-level TMR evaluator training (subset of the research slot_loss.py: anchor map loader and the per-anchor
(1+K)-way cross entropy)."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def load_anchor_map(manifests: list[Path], clip_ids: list[str], texts: list[str],
                    *, allow_missing: bool = False) -> tuple[dict[int, list[dict]], dict]:
    """Map the negative manifests (output of scripts/build_event_tmr_negatives.py) to dataset row numbers.

    Returns ``{row: [{slot, old, new, neg_text, verb}, ...]}`` and statistics. Only records with ``usable == True`` are kept.
    Hard checks (no silent degradation):
      * the source_event_id of every usable record occurs **exactly once** among clip_ids (allow_missing only for --val-limit truncation);
      * the positive text equals the dataset's local_text character for character -- otherwise negative and positive texts are not normalised alike and the answer leaks;
      * negative text != positive text; one anchor has at most one record per slot (K is bounded per slot).
    """
    pos = {}
    for i, c in enumerate(clip_ids):
        assert c not in pos, f'duplicate clip_id: {c}'
        pos[c] = i
    amap: dict[int, list[dict]] = defaultdict(list)
    st = {'manifests': [], 'n_usable': 0, 'n_missing': 0}
    for m in manifests:
        n_use = 0
        for line in open(m):
            r = json.loads(line)
            if r.get('usable') is not True:
                continue
            n_use += 1
            i = pos.get(r['source_event_id'])
            if i is None:
                if allow_missing:
                    st['n_missing'] += 1
                    continue
                raise KeyError(f"{m.name}: {r['source_event_id']} is not in the dataset")
            assert r['local_text_positive'] == texts[i], (
                f"{r['source_event_id']}: positive text differs {r['local_text_positive']!r} vs {texts[i]!r}")
            neg = r['local_text_negative']
            assert isinstance(neg, str) and neg and neg != texts[i], f"{r['source_event_id']}: invalid negative text {neg!r}"
            assert all(e['slot'] != r['edited_slot'] for e in amap[i]), \
                f"{r['source_event_id']}: slot {r['edited_slot']} has two negatives"
            amap[i].append({'slot': r['edited_slot'], 'old': r['old_slot_value'], 'new': r['new_slot_value'],
                            'neg_text': neg, 'verb': r['verb']})
        st['manifests'].append({'path': str(m), 'sha256': file_sha256(m), 'n_usable': n_use})
        st['n_usable'] += n_use
    amap = dict(amap)
    st['n_anchors'] = len(amap)
    st['K_hist'] = {str(k): sum(1 for v in amap.values() if len(v) == k) for k in sorted({len(v) for v in amap.values()})}
    st['by_slot_value'] = dict(sorted(_count(e['slot'] + ':' + e['old'] for v in amap.values() for e in v).items()))
    return amap, st


def _count(it):
    d = defaultdict(int)
    for x in it:
        d[x] += 1
    return dict(d)


def slot_loss_from_logits(logits: list[torch.Tensor]) -> torch.Tensor:
    """Per-anchor (1+K)-way cross entropy (label 0 = positive text), averaged over anchors. K_i may differ, so anchors are computed one by one."""
    assert logits, 'must not be called without eligible anchors (the caller skips L_slot)'
    ls = [F.cross_entropy(z.unsqueeze(0), z.new_zeros(1, dtype=torch.long)) for z in logits]
    return torch.stack(ls).mean()
