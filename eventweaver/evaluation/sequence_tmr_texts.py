"""Write the captions the sequence-level TMR training looks up (train + val shards) for scripts/build_text_cache.py.
usage: python -m eventweaver.evaluation.sequence_tmr_texts --out sequence_tmr_texts.txt
       python scripts/build_text_cache.py --texts-file sequence_tmr_texts.txt --batch-size 1 --max-len 256 \\
           --out-dir $EVENTWEAVER_DATA_ROOT/inputs/sequence_tmr_text_cache
       python -m eventweaver.evaluation.sequence_tmr_train --text-cache $EVENTWEAVER_DATA_ROOT/inputs/sequence_tmr_text_cache \\
           --out-dir runs/sequence_tmr --accelerator gpu"""
import argparse
from pathlib import Path

from eventweaver.evaluation import sequence_tmr_train as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    texts = {c for part in ('train', 'val') for *_, caps in S.load_segments(S.SPLITS[part]) for c in caps}
    if any(not t or '\n' in t for t in texts):
        raise ValueError('empty or multi-line caption')
    a.out.write_text(''.join(t + '\n' for t in sorted(texts)))
    print(f'{len(texts)} texts -> {a.out}')


if __name__ == '__main__':
    main()
