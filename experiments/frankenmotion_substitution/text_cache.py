#!/usr/bin/env python3
"""CLIP embeddings of the EventWeaver label texts and the merged text cache used by both label arms. Same recipe as
FrankenMotion prepare/compute_clip_embeddings.py: ViT-B/32, tokenize(truncate=True), encode_text().float(), on CUDA, so
the values are fp16 values stored as float32 (the official cache has the same property).

Subcommands
  list   (CPU) every annotation text of an adapter output (all channels, all samples, as the official cache is built)
         minus those already in the official cache -> <out>/new_texts.json (sorted; with count and sha).
  embed  (GPU) embeds the new texts after three checks on a random sample of official texts (seed 0):
         G1 recomputed vs official rows: cosine >= 0.9999 per row (bitwise-equal share, max |diff| and the diff in fp16
            spacings are reported only: GPU / torch builds do not reproduce the official values bit for bit);
         G2 every value is exactly representable in fp16;
         G3 control: appending " quickly" changes the embedding far more than recomputation does (median 1 - cos of the
            control >= 100 x the largest 1 - cos of the recomputation).
         -> <out>/new_emb.npy (rows in new_texts.json order) + embed_report.json
  merge  (CPU) <out>/clip/{clip.npy, clip_index.json, clip_slice.npy} = the official rows unchanged + the new rows
         appended; checks M1 official rows / index / slices unchanged, M2 one row per text, M3 every annotation text of
         the given adapters is in the merged index.
usage: python -m experiments.frankenmotion_substitution.text_cache list  --adapter ADAPTERS/eventweaver --out-dir TEXT_CACHE
       python -m experiments.frankenmotion_substitution.text_cache embed --out-dir TEXT_CACHE [--n-check 2000]
       python -m experiments.frankenmotion_substitution.text_cache merge --out-dir TEXT_CACHE --check-adapter A [--check-adapter B]
Official cache: $EVENTWEAVER_FRANKENSTEIN/text_embeddings/clip."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from experiments.frankenmotion_substitution import paths


def sha(b):
    return hashlib.sha256(b).hexdigest()


def official_dir():
    return paths.frankenstein_dir() / 'text_embeddings/clip'


def ann_texts(adapter):
    A = json.load(open(Path(adapter) / 'annotations/annotations.json'))
    return {an['text'] for v in A.values() for an in v['annotations']}


def cmd_list(a):
    idx = json.load(open(official_dir() / 'clip_index.json'))
    t = ann_texts(a.adapter)
    new = sorted(x for x in t if x not in idx)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({'texts': new}, ensure_ascii=False).encode()
    (out / 'new_texts.json').write_bytes(raw)
    rep = {'n_texts_in_annotations': len(t), 'n_in_official_cache': len(t) - len(new), 'n_new': len(new),
           'new_texts_sha256': sha(raw)}
    (out / 'list_report.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return 0


def fp16_exact(x):
    return bool((x.astype(np.float16).astype(np.float32) == x).all())


def cos(x, y):
    return (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)


def load_encoder():
    import clip
    import torch
    assert torch.cuda.is_available(), 'the official cache holds GPU fp16 values: run on CUDA'
    m, _ = clip.load('ViT-B/32', device='cuda', download_root=os.path.expanduser('~/.cache/clip')); m.eval()

    def enc(tt):
        res = []
        with torch.no_grad():
            for i in range(0, len(tt), 256):                       # = official batch size 256
                res.append(m.encode_text(clip.tokenize(tt[i:i + 256], truncate=True).cuda()).float().cpu().numpy())
        return np.concatenate(res) if res else np.zeros((0, 512), np.float32)
    return enc, {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__}


def equiv_checks(enc, texts, got, ref):
    d = np.abs(got - ref)
    spacing = np.spacing(np.abs(ref).astype(np.float16)).astype(np.float32)
    c = cos(got, ref)
    k = min(300, len(texts))
    ctl = enc([t + ' quickly' for t in texts[:k]])
    cc = cos(ctl, ref[:k])
    rep = {'n_check': len(texts), 'cos_min': float(c.min()), 'G1_pass': bool(c.min() >= 0.9999),
           'frac_bitwise_equal': float((d == 0).mean()), 'max_abs_diff': float(d.max()),
           'max_diff_in_fp16_spacing': float((d / spacing).max()),
           'G2_fp16_exact': fp16_exact(got),
           'G3_control_1mcos_median': float(np.median(1 - cc)), 'G3_recompute_1mcos_max': float((1 - c).max())}
    rep['G3_ratio'] = rep['G3_control_1mcos_median'] / max(rep['G3_recompute_1mcos_max'], 1e-12)
    rep['G3_pass'] = rep['G3_ratio'] >= 100
    return rep, rep['G1_pass'] and rep['G2_fp16_exact'] and rep['G3_pass']


def cmd_embed(a):
    out = Path(a.out_dir)
    new = json.loads((out / 'new_texts.json').read_text())['texts']
    off = official_dir()
    idx = json.load(open(off / 'clip_index.json')); emb = np.load(off / 'clip.npy', mmap_mode='r'); sl = np.load(off / 'clip_slice.npy')
    enc, env = load_encoder()
    random.seed(0); pick = random.sample(sorted(idx), a.n_check)
    got = enc(pick); ref = np.stack([emb[sl[idx[t]][0]] for t in pick]).astype(np.float32)
    rep, ok = equiv_checks(enc, pick, got, ref)
    rep = {**env, **rep}
    if ok:
        t0 = time.time()
        E = enc(new).astype(np.float32)
        rep.update(n_new=len(new), new_fp16_exact=fp16_exact(E), embed_s=round(time.time() - t0, 1))
        ok = rep['new_fp16_exact'] and E.shape == (len(new), 512)
        np.save(out / 'new_emb.npy', E)
        rep['new_emb_sha256'] = sha((out / 'new_emb.npy').read_bytes())
    rep['all_ok'] = bool(ok)
    (out / 'embed_report.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return 0 if ok else 1


def cmd_merge(a):
    out = Path(a.out_dir)
    new = json.loads((out / 'new_texts.json').read_text())['texts']
    E = np.load(out / 'new_emb.npy')
    off = official_dir()
    idx = json.load(open(off / 'clip_index.json')); emb = np.load(off / 'clip.npy'); sl = np.load(off / 'clip_slice.npy')
    n0 = emb.shape[0]
    assert E.shape == (len(new), emb.shape[1]) and not (set(new) & set(idx))
    assert sorted(sl[:, 0].tolist()) == list(range(n0)) and (sl[:, 1] - sl[:, 0] == 1).all() and len(idx) == n0
    emb2 = np.concatenate([emb, E.astype(emb.dtype)])
    idx2 = dict(idx); sl2 = [list(map(int, r)) for r in sl]
    for j, t in enumerate(new):
        idx2[t] = len(sl2); sl2.append([n0 + j, n0 + j + 1])
    c = out / 'clip'; c.mkdir(parents=True, exist_ok=True)
    np.save(c / 'clip.npy', emb2); np.save(c / 'clip_slice.npy', np.asarray(sl2, dtype=sl.dtype))
    (c / 'clip_index.json').write_text(json.dumps(idx2, ensure_ascii=False))
    e3 = np.load(c / 'clip.npy'); s3 = np.load(c / 'clip_slice.npy'); i3 = json.load(open(c / 'clip_index.json'))
    m1 = bool(np.array_equal(e3[:n0], emb)) and bool(np.array_equal(s3[:n0], sl)) and all(i3[t] == idx[t] for t in idx)
    m2 = len(i3) == e3.shape[0] == s3.shape[0] and bool(np.array_equal(e3[n0:], E))
    miss = {s: sorted(t for t in ann_texts(s) if t not in i3)[:5] for s in a.check_adapter}
    m3 = all(not v for v in miss.values())
    rep = {'n_official': n0, 'n_new': len(new), 'n_total': int(e3.shape[0]), 'M1_official_unchanged': m1, 'M2_one_row_per_text': m2,
           'M3_missing_examples': miss, 'M3_all_present': m3,
           'sha256': {f: sha((c / f).read_bytes()) for f in ('clip.npy', 'clip_index.json', 'clip_slice.npy')}}
    rep['all_ok'] = m1 and m2 and m3
    (out / 'merge_report.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: rep[k] for k in ('n_official', 'n_new', 'n_total', 'all_ok')}, ensure_ascii=False))
    return 0 if rep['all_ok'] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list'); p.add_argument('--adapter', required=True); p.add_argument('--out-dir', required=True)
    p = sub.add_parser('embed'); p.add_argument('--out-dir', required=True); p.add_argument('--n-check', type=int, default=2000)
    p = sub.add_parser('merge'); p.add_argument('--out-dir', required=True); p.add_argument('--check-adapter', action='append', default=[])
    a = ap.parse_args()
    return {'list': cmd_list, 'embed': cmd_embed, 'merge': cmd_merge}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
