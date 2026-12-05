#!/usr/bin/env python3
"""Text list of the three ruler libraries (every local_text of train / mirror_train / val / test, deduplicated, sorted,
one per line), the input of the TMR text cache:
  python -m experiments.frankenmotion_substitution.rulers.texts [--out texts.txt]
  python scripts/build_text_cache.py --texts-file texts.txt --batch-size 1 --max-len 256 --out-dir <rulers>/text_cache
(batch size 1 and max length 256 as for the HumanML3D event text cache: no truncation.)"""
import argparse
import json
import sys
from pathlib import Path

from experiments.frankenmotion_substitution.rulers import common as C


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', type=Path, default=C.root() / 'texts.txt')
    a = ap.parse_args()
    texts, per = set(), {}
    for r in ('F', 'E', 'S'):
        lib = C.lib_dir(r)
        C.require_built(lib, 5 if r == 'S' else 10)
        s = set()
        for sp in ('train', 'mirror_train', 'val', 'test'):
            for l in open(lib / sp / 'clips.jsonl'):
                t = json.loads(l)['local_text']
                assert '\n' not in t and t.strip() == t and t, repr(t)
                s.add(t)
        per[lib.name] = len(s)
        texts |= s
    a.out.write_text('\n'.join(sorted(texts)) + '\n')
    print(json.dumps({'per_library': per, 'union': len(texts), 'out': str(a.out)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
