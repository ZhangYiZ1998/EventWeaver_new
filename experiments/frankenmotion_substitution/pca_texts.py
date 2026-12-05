#!/usr/bin/env python3
"""The text list the shared PCA is fitted on: the train texts of both label arms (union) plus the empty string, built
the way the official cache is ({""} + all annotation texts, deduplicated; FrankenMotion
prepare/compute_clip_embeddings.py) but restricted to one split. Each --source is a label_adapter.py output directory
(annotations/annotations.json and annotations/splits/).
Output json {texts: [... sorted ...], report: {...}}; a text missing from the cache index -> exit 1, nothing written.
usage: python -m experiments.frankenmotion_substitution.pca_texts --source frankenmotion=DIR --source eventweaver=DIR
       --cache-index TEXT_CACHE/clip/clip_index.json --out pca_texts.json [--split train]"""
import argparse
import json
import sys
from pathlib import Path


def load_source(d: Path):
    ann = json.loads((d / 'annotations/annotations.json').read_text())
    splits = {s: [l.strip() for l in (d / f'annotations/splits/{s}.txt').read_text().splitlines() if l.strip()]
              for s in ('train', 'val', 'test')}
    return ann, splits


def texts_of(ann, ids):
    out = set()
    for k in ids:
        for a in ann[k]['annotations']:
            out.add(a['text'])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--source', action='append', required=True, help='name=adapter_dir')
    ap.add_argument('--split', default='train')
    ap.add_argument('--cache-index', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    index = json.loads(Path(a.cache_index).read_text())
    texts = {''}
    rep = {'split': a.split, 'sources': {}, 'include_empty_string': True}
    for s in a.source:
        name, path = s.split('=', 1)
        d = Path(path).resolve()
        ann, splits = load_source(d)
        ids = splits[a.split]
        missing_ids = [k for k in ids if k not in ann]
        assert not missing_ids, (name, missing_ids[:5])
        mine = texts_of(ann, ids)
        others = set()
        for sp, sp_ids in splits.items():
            if sp != a.split:
                others |= texts_of(ann, sp_ids)
        rep['sources'][name] = {'n_ids': len(ids), 'n_texts': len(mine), 'n_texts_only_in_other_splits': len(others - mine)}
        texts |= mine
    texts = sorted(texts)
    missing = [t for t in texts if t not in index]
    rep.update(n_texts=len(texts), n_cache_rows=len(index), n_missing_in_cache=len(missing), missing_examples=missing[:10])
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if missing:
        return 1
    Path(a.out).write_text(json.dumps({'texts': texts, 'report': rep}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
