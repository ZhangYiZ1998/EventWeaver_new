"""Write the texts the event-TMR evaluator looks up (the events' local_text, and for training the hard negatives) for
scripts/build_text_cache.py.
usage (scoring):  python -m eventweaver.evaluation.event_tmr.texts --split val test --out event_texts.txt
       python scripts/build_text_cache.py --texts-file event_texts.txt --batch-size 1 --max-len 256 \\
           --out-dir $EVENTWEAVER_DATA_ROOT/inputs/event_tmr_text_cache
usage (training): python -m eventweaver.evaluation.event_tmr.texts --split train mirror_train val \\
           --negatives $EVENTWEAVER_DATA_ROOT/inputs/event_tmr_negatives --out event_train_texts.txt
       (then build_text_cache.py into a separate cache directory and pass it to event_tmr.train --text-cache)"""
import argparse
import json
from pathlib import Path

from eventweaver.evaluation.event_tmr import hev_common as HC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', nargs='+', default=['val', 'test'], choices=['train', 'mirror_train', 'val', 'test'])
    ap.add_argument('--negatives', type=Path, default=None,
                    help='also list local_text_negative of every *.jsonl in this directory (scripts/build_event_tmr_negatives.py)')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    texts = set()
    for sp in a.split:
        for line in open(HC.CLIPS / sp / 'clips.jsonl'):
            t = json.loads(line)['local_text']
            if not t or '\n' in t:
                raise ValueError(f'{sp}: empty or multi-line local_text')
            texts.add(t)
    if a.negatives is not None:
        files = sorted(a.negatives.glob('*.jsonl'))
        if not files:
            raise FileNotFoundError(f'no negatives in {a.negatives}')
        for f in files:
            for line in open(f):
                texts.add(json.loads(line)['local_text_negative'])
    a.out.write_text(''.join(t + '\n' for t in sorted(texts)))
    print(f'{len(texts)} texts -> {a.out}')


if __name__ == '__main__':
    main()
