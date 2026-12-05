#!/usr/bin/env python
"""Event-level / sequence-level Judge evaluation (frozen version v2). judge = s0 of J141V3_D5ESC2 (the frozen Judge release; weights are referenced, not copied).

Role: the Judge is used only as a **per-verb binary detector** -- it judges "does this look like the verb the Judge learned", not motion quality;
its scores are Judge-convention diagnostics. It does not judge whole-sentence correctness or order.

Conventions:
  * two readings: generation with given times -> `--level window`: forward over the whole 141-D sequence, the Judge's own top-k pooling only within the event interval [start, end);
    generation without given times -> `--level seq`: pooling over the whole sequence (= the Judge's native pooled score), "present or not" for every verb head in the text.
    In both, pooled >= 0.5 = pass.
  * statistics: success rate = share of positives that pass (several samples -> per positive the share of passing samples); false-positive rate = share of negatives (other samples whose text lacks the head) that pass under that head;
    one interval per negative sample (window: one event interval of the sample; seq: the whole sequence), <= 300, seed = sha256(head name), independent of the bank => identical across arms / samples.
  * scored heads follow the Judge-side reliability tables of this release (two, chosen by level, same rule: on val succ > 0.75 and fpr <= 0.25; < 10 positives insufficient, < 20 small_n):
    window -> `reliability_table_window_v1.json` (strict: events without a cut window count as failures); seq -> `reliability_table_seq_v1.json`.
    reliable heads are scored, small_n heads only if requested downstream (`--include-small-n`); unreliable / insufficient heads are reported, not scored.

subcommands:
  score     --level window|seq --bank B.npz [B2.npz ...] --out-dir D [--key-field K] [--cluster-field C]
            window: --events E.jsonl (per line K, head, start, end, frames at 30 fps, half-open; optional event_id, C) [--text-heads T.jsonl]
            seq   : --text-heads T.jsonl (required; per line {K, heads: [...], optional C}: all verb heads of the sample's text = positives, each head once)
            bank = {feat141 [N,Tmax,141] + lengths [N] + sample_ids [N]}, or {feat141 [sum T,141] + offsets + lengths + sample_ids};
            several banks = several samples of the same items (same sample_id set and lengths). 141-D in the motion16_to_141d convention (raw values, not normalised).
  summarize --run-dir D [--heads H.json] [--include-small-n] → D/summary.json
  compare   --a DA --b DB [--heads H.json] [--include-small-n] --out F.json   (a - b, paired per positive, cluster bootstrap 2000 times; both sides must have the same level and inputs)
"""
import argparse, hashlib, importlib.util, json, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / 'configs'   # reliability tables
TABLES = {'window': (HERE / 'reliability_table_window_v1.json', 'event_reliability_v1'),
          'seq': (HERE / 'reliability_table_seq_v1.json', 'seq_reliability_v1')}
LEVELS = tuple(TABLES)
THR = 0.5
N_NEG = 300
NB = 2000
VERSION = 'eventjudge_v2'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def load_table(level):
    path, ver = TABLES[level]
    t = json.load(open(path))
    assert t['version'] == ver and t['rule']['threshold'] == THR, f'{path} is not a {level}-level reliability table or its threshold is not {THR}'
    return t


# ---------------- judge ----------------
class Judge:
    def __init__(self, device='cpu'):
        import torch
        self.torch = torch
        torch.set_grad_enabled(False)
        from eventweaver import eventgeter_bridge
        EX = eventgeter_bridge.module('eventgeter.extraction.cli')
        EX.check_manifest(full=True)                                      # downloaded assets unchanged
        self.JF, self.net, _ = EX.load_judge(device)                      # J141V3 variant is checked there
        self.pool = self.JF.AJ.mil_topk_pool_2d_masked
        if getattr(self.pool, 'topk_mode', None) != 'time':
            raise RuntimeError('pooling function is not the J141V3 time convention')
        self.EX, self.dev, self.ckpt = EX, torch.device(device), EX.CKPT
        self.heads = set(self.net.heads)

    def features(self, f141):
        """f141 [T,141] (motion16_to_141d convention) -> backbone features (whole sequence, temporal mask all True)."""
        x = self.JF.pack141(np.asarray(f141, dtype=np.float32)).float().unsqueeze(0)[:, :, :22, :12].to(self.dev)
        tm = self.torch.ones(x.shape[:2], dtype=self.torch.bool, device=self.dev)
        return self.net.backbone(self.net._prepare_input(x), time_mask=tm), x.shape[1]

    def window_probs(self, feat, T, head, windows):
        """Several intervals [(s, e)] of one head on one motion -> list of pooled probabilities; (0, T) = whole sequence = native pooled."""
        if head not in self.heads:
            raise KeyError(f'{head!r} has no Judge head')
        lg = self.net.heads[head](feat)
        m = self.torch.zeros((len(windows), T), dtype=self.torch.bool, device=self.dev)
        for i, (s, e) in enumerate(windows):
            if not (0 <= s < e <= T):
                raise ValueError(f'interval [{s},{e}) outside [0,{T})')
            m[i, s:e] = True
        out = self.pool(lg.expand(len(windows), -1, -1), m, self.net.cfg)
        return [float(p) for p in self.torch.sigmoid(out).cpu()]

    def native_pooled(self, f141, head):
        """Official forward (whole sequence) -- used by the checks to verify the decomposition."""
        x = self.JF.pack141(np.asarray(f141, dtype=np.float32)).float().unsqueeze(0)[:, :, :22, :12].to(self.dev)
        tm = self.torch.ones(x.shape[:2], dtype=self.torch.bool, device=self.dev)
        return float(self.net(x, [head], tm)['pooled_probs'][0])


# ---------------- inputs ----------------
class Bank:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        need = {'feat141', 'lengths', 'sample_ids'}
        if not need <= set(z.files):
            raise ValueError(f'{path} lacks keys {sorted(need - set(z.files))}')
        self.F, self.L = z['feat141'], np.asarray(z['lengths']).astype(np.int64)
        self.ids = [str(s) for s in z['sample_ids']]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError(f'{path} has duplicate sample_id')
        if self.F.ndim == 3:
            if self.F.shape[2] != 141 or self.F.shape[0] != len(self.ids) or len(self.L) != len(self.ids) or self.L.max() > self.F.shape[1]:
                raise ValueError(f'{path} shape mismatch: feat141 {self.F.shape}, lengths {self.L.shape}')
            self.off = None
        elif self.F.ndim == 2:
            if 'offsets' not in z.files:
                raise ValueError(f'{path} has flat feat141 but no offsets')
            self.off = np.asarray(z['offsets']).astype(np.int64)
            if self.F.shape[1] != 141 or len(self.off) != len(self.ids) + 1 or not np.array_equal(np.diff(self.off), self.L) or self.off[-1] != len(self.F):
                raise ValueError(f'{path} offsets / lengths / feat141 are inconsistent')
        else:
            raise ValueError(f'{path} feat141 has {self.F.ndim} dimensions')
        if (self.L <= 0).any():
            raise ValueError(f'{path} has samples of length <= 0')
        self.row = {s: i for i, s in enumerate(self.ids)}
        self.path, self.sha = str(path), sha256(path)

    def length(self, sid):
        return int(self.L[self.row[sid]])

    def motion(self, sid):
        i = self.row[sid]
        x = self.F[i, :self.L[i]] if self.off is None else self.F[self.off[i]:self.off[i + 1]]
        x = np.asarray(x, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f'{self.path} sample {sid} has non-finite values')
        return x


def read_events(path, key, cluster, banks, heads):
    ev, drop = [], defaultdict(int)
    ids = set(banks[0].ids)
    for ln, l in enumerate(open(path)):
        r = json.loads(l)
        for f in (key, 'head', 'start', 'end'):
            if f not in r:
                raise ValueError(f'{path}:{ln + 1} lacks field {f}')
        k = str(r[key])
        if k not in ids:
            drop['key_not_in_bank'] += 1; continue
        if r['head'] not in heads:
            drop['head_not_in_judge'] += 1; continue
        s, e = int(r['start']), int(r['end'])
        T = banks[0].length(k)
        if not (0 <= s < e <= T):
            raise ValueError(f'{path}:{ln + 1} interval [{s},{e}) exceeds the length {T} of sample {k}')
        ev.append({'event_id': str(r.get('event_id', f"{k}#{r['head']}#{s}-{e}")), 'key': k, 'head': r['head'], 'start': s, 'end': e,
                   'cluster': str(r.get(cluster, k))})
    if len({x['event_id'] for x in ev}) != len(ev):
        raise ValueError('duplicate event_id')
    return ev, dict(drop)


def read_text_heads(path, key, cluster):
    """-> {key: (set(heads), cluster)}; a key occurring twice is an error."""
    TH = {}
    for ln, l in enumerate(open(path)):
        r = json.loads(l)
        for f in (key, 'heads'):
            if f not in r:
                raise ValueError(f'{path}:{ln + 1} lacks field {f}')
        k = str(r[key])
        if k in TH:
            raise ValueError(f'{path}:{ln + 1} duplicate sample {k}')
        if not isinstance(r['heads'], list):
            raise ValueError(f'{path}:{ln + 1} heads is not a list')
        TH[k] = (set(r['heads']), str(r.get(cluster, k)))
    return TH


def seq_events(TH, banks, heads):
    """seq: one whole-sequence positive per (sample, Judge head in its text)."""
    ev, drop = [], defaultdict(int)
    ids = set(banks[0].ids)
    for k in sorted(TH):
        if k not in ids:
            drop['key_not_in_bank'] += 1; continue
        hs, c = TH[k]
        for h in sorted(hs):
            if h not in heads:
                drop['head_not_in_judge'] += 1; continue
            ev.append({'event_id': f'{k}#{h}#seq', 'key': k, 'head': h, 'start': 0, 'end': banks[0].length(k), 'cluster': c})
    return ev, dict(drop)


def pick_negatives(cand_windows, text_heads, heads, n_neg=N_NEG):
    """Per head: among samples whose text lacks the head, one candidate interval per sample, <= n_neg; seed = sha256(head name). Independent of the bank => identical across samples / arms.
    cand_windows: key -> [(start, end, event_id or None)] (window: the sample's event intervals; seq: [(0, T, None)]). -> {head: [(key, s, e, event_id)]}"""
    keys = sorted(cand_windows)
    neg = {}
    for h in sorted(heads):
        rng = np.random.default_rng(int(hashlib.sha256(h.encode()).hexdigest()[:8], 16))
        cand = [k for k in keys if h not in text_heads[k]]
        pick = sorted(rng.choice(cand, min(n_neg, len(cand)), replace=False).tolist()) if cand else []
        neg[h] = [(k, *cand_windows[k][int(rng.integers(len(cand_windows[k])))]) for k in pick]
    return neg


def cmd_score(a):
    t0 = time.time()
    if a.level not in LEVELS:
        raise ValueError(f'--level must be one of {LEVELS}')
    banks = [Bank(p) for p in a.bank]
    for b in banks[1:]:
        if set(b.ids) != set(banks[0].ids) or any(b.L[b.row[s]] != banks[0].L[banks[0].row[s]] for s in b.ids):
            raise ValueError(f'{b.path} and {banks[0].path} differ in sample set or lengths (several banks must be samples of the same items)')
    J = Judge(a.device)
    if a.level == 'window':
        if a.events is None:
            raise ValueError('--level window requires --events')
        ev, drop = read_events(a.events, a.key_field, a.cluster_field, banks, J.heads)
        if a.text_heads:
            TH = {k: v[0] for k, v in read_text_heads(a.text_heads, a.key_field, a.cluster_field).items()}
            miss = {x['key'] for x in ev} - set(TH)
            if miss:
                raise ValueError(f'text-heads lacks {len(miss)} samples')
            neg_basis = 'text_heads'
        else:
            TH = defaultdict(set)
            for x in ev:
                TH[x['key']].add(x['head'])
            neg_basis = 'events_file'
        for x in ev:
            if x['head'] not in TH[x['key']]:
                raise ValueError(f"the head of {x['event_id']} is not in the sample's text-heads")
        cw = defaultdict(list)
        for x in ev:
            cw[x['key']].append((x['start'], x['end'], x['event_id']))
    else:
        if a.events is not None or a.text_heads is None:
            raise ValueError('--level seq uses only --text-heads (positives = heads in the text), not --events')
        THc = read_text_heads(a.text_heads, a.key_field, a.cluster_field)
        ev, drop = seq_events(THc, banks, J.heads)
        TH = {k: v[0] for k, v in THc.items()}
        cw = {k: [(0, banks[0].length(k), None)] for k in TH if k in banks[0].row}    # samples whose text has no Judge head are negative candidates too
        neg_basis = 'text_heads'
    if not ev:
        raise SystemExit('no positives to evaluate')
    neg = pick_negatives(cw, TH, {x['head'] for x in ev}, a.n_neg)
    need = defaultdict(lambda: defaultdict(list))                       # key → head → [(kind, idx, s, e)]
    for i, x in enumerate(ev):
        need[x['key']][x['head']].append(('pos', i, x['start'], x['end']))
    for h, lst in neg.items():
        for j, (k, s, e, _) in enumerate(lst):
            need[k][h].append(('neg', j, s, e))
    P = np.full((len(banks), len(ev)), np.nan); NG = {h: np.full((len(banks), len(lst)), np.nan) for h, lst in neg.items()}
    for r, b in enumerate(banks):
        for n, (k, hd) in enumerate(sorted(need.items())):
            feat, T = J.features(b.motion(k))
            for h, items in hd.items():
                pr = J.window_probs(feat, T, h, [(s, e) for _, _, s, e in items])
                for (kind, i, _, _), p in zip(items, pr):
                    if kind == 'pos':
                        P[r, i] = p
                    else:
                        NG[h][r, i] = p
            if n % 500 == 0:
                print(f'bank {r + 1}/{len(banks)} | sample {n}/{len(need)} | {time.time() - t0:.0f}s', flush=True)
    assert np.isfinite(P).all() and all(np.isfinite(v).all() for v in NG.values())
    tab = load_table(a.level)['heads']
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with open(a.out_dir / 'events.jsonl', 'w') as f:
        for i, x in enumerate(ev):
            t = tab.get(x['head'], {'tier': 'insufficient', 'small_n': False})
            f.write(json.dumps({**x, 'tier': t['tier'], 'small_n': t['small_n'], 'probs': [round(float(v), 6) for v in P[:, i]],
                                'pass_frac': float(np.mean(P[:, i] >= THR))}, ensure_ascii=False) + '\n')
    with open(a.out_dir / 'negatives.jsonl', 'w') as f:
        for h, lst in neg.items():
            for j, (k, s, e, eid) in enumerate(lst):
                f.write(json.dumps({'head': h, 'key': k, 'start': s, 'end': e, 'event_id': eid, 'probs': [round(float(v), 6) for v in NG[h][:, j]],
                                    'pass_frac': float(np.mean(NG[h][:, j] >= THR))}, ensure_ascii=False) + '\n')
    meta = {'version': VERSION, 'level': a.level, 'argv': sys.argv, 'banks': [{'path': b.path, 'sha256': b.sha} for b in banks],
            'events': str(a.events) if a.events else None, 'events_sha256': sha256(a.events) if a.events else None,
            'text_heads': str(a.text_heads) if a.text_heads else None, 'text_heads_sha256': sha256(a.text_heads) if a.text_heads else None,
            'negatives_basis': neg_basis, 'n_events': len(ev), 'dropped': drop, 'n_neg_per_head_max': a.n_neg, 'threshold': THR,
            'judge_ckpt_sha256': sha256(J.ckpt), 'table_sha256': sha256(TABLES[a.level][0]), 'seconds': round(time.time() - t0, 1)}
    (a.out_dir / 'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    s = summarize(a.out_dir, None, False); (a.out_dir / 'summary.json').write_text(json.dumps(s, ensure_ascii=False, indent=1))
    print(json.dumps(s['macro'], ensure_ascii=False), f'{time.time() - t0:.0f}s', flush=True)


# ---------------- summary / comparison ----------------
def scored_heads(present, level, heads_file, include_small_n):
    tab = load_table(level)['heads']
    want = set(json.load(open(heads_file))) if heads_file else None
    out = []
    for h in sorted(present):
        t = tab.get(h)
        if t and t['tier'] == 'reliable' and (include_small_n or not t['small_n']) and (want is None or h in want):
            out.append(h)
    return out


def load_run(d):
    ev = [json.loads(l) for l in open(Path(d) / 'events.jsonl')]
    ng = [json.loads(l) for l in open(Path(d) / 'negatives.jsonl')]
    meta = json.load(open(Path(d) / 'run_meta.json'))
    if meta.get('version') != VERSION or meta.get('level') not in LEVELS:
        raise ValueError(f'{d} is not an output of {VERSION} (version {meta.get("version")}, level {meta.get("level")})')
    return ev, ng, meta


def summarize(d, heads_file, include_small_n):
    ev, ng, meta = load_run(d)
    lv = meta['level']; tab = load_table(lv)['heads']
    per = {}
    for h in sorted({x['head'] for x in ev}):
        pe = [x['pass_frac'] for x in ev if x['head'] == h]; pn = [x['pass_frac'] for x in ng if x['head'] == h]
        t = tab.get(h, {'tier': 'insufficient', 'small_n': False})
        per[h] = {'tier': t['tier'], 'small_n': t['small_n'], 'n_events': len(pe), 'succ': round(float(np.mean(pe)), 4),
                  'n_neg': len(pn), 'fpr': round(float(np.mean(pn)), 4) if pn else None}
    sh = scored_heads(per, lv, heads_file, include_small_n)
    mac = {'n_scored_heads': len(sh), 'include_small_n': include_small_n,
           'succ': round(float(np.mean([per[h]['succ'] for h in sh])), 4) if sh else None,
           'fpr': round(float(np.mean([per[h]['fpr'] for h in sh if per[h]['fpr'] is not None])), 4) if sh else None,
           'n_runs': len(meta['banks'])}
    return {'version': VERSION, 'level': lv, 'run_dir': str(d), 'threshold': THR, 'macro': mac, 'scored_heads': sh,
            'not_scored': {h: per[h]['tier'] + ('/small_n' if per[h]['small_n'] else '') for h in per if h not in sh}, 'per_head': per,
            'caveat': 'Judge-convention diagnostics (no naturalness / slots / order / unreliable heads)'}


def compare(da, db, heads_file, include_small_n, seed=0):
    ea, na, ma = load_run(da); eb, nb_, mb = load_run(db)
    if ma['level'] != mb['level']:
        raise ValueError(f"the two sides have different levels ({ma['level']} vs {mb['level']}); cannot pair")
    if ma['events_sha256'] != mb['events_sha256'] or ma['text_heads_sha256'] != mb['text_heads_sha256']:
        raise ValueError('the two sides use different events / text-heads files; cannot pair')
    A = {x['event_id']: x for x in ea}; B = {x['event_id']: x for x in eb}
    if set(A) != set(B):
        raise ValueError('the two sides have different positive sets')
    lv = ma['level']
    sh = scored_heads({x['head'] for x in ea}, lv, heads_file, include_small_n)
    if not sh:
        raise ValueError('no scored heads')
    ids = [i for i in sorted(A) if A[i]['head'] in sh]
    d = np.array([A[i]['pass_frac'] - B[i]['pass_frac'] for i in ids])
    hi = np.array([sh.index(A[i]['head']) for i in ids])
    cl = sorted({A[i]['cluster'] for i in ids}); ci = {c: k for k, c in enumerate(cl)}
    mem = defaultdict(list)
    for j, i in enumerate(ids):
        mem[ci[A[i]['cluster']]].append(j)
    mem = [np.array(mem[k]) for k in range(len(cl))]

    def macro(idx):
        s = np.bincount(hi[idx], weights=d[idx], minlength=len(sh)); n = np.bincount(hi[idx], minlength=len(sh))
        return float((s[n > 0] / n[n > 0]).mean())
    m0 = macro(np.arange(len(ids)))
    rng = np.random.default_rng(seed)
    bs = np.array([macro(np.concatenate([mem[k] for k in rng.integers(0, len(cl), len(cl))])) for _ in range(NB)])
    lo, up = np.percentile(bs, [2.5, 97.5])
    sa, sb = summarize(da, heads_file, include_small_n), summarize(db, heads_file, include_small_n)
    return {'version': VERSION, 'level': lv, 'a': str(da), 'b': str(db), 'n_scored_heads': len(sh), 'n_events': len(ids), 'n_clusters': len(cl),
            'succ_diff_macro': round(m0, 5), 'ci95': [round(float(lo), 5), round(float(up), 5)], 'ci_excludes_0': bool(lo > 0 or up < 0),
            'succ_a': sa['macro']['succ'], 'succ_b': sb['macro']['succ'], 'fpr_a': sa['macro']['fpr'], 'fpr_b': sb['macro']['fpr'],
            'n_runs': [len(ma['banks']), len(mb['banks'])], 'bootstrap': {'n': NB, 'seed': seed, 'unit': 'cluster'}, 'scored_heads': sh,
            'caveat': sa['caveat']}


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('score')
    s.add_argument('--level', required=True, choices=LEVELS)
    s.add_argument('--bank', type=Path, nargs='+', required=True); s.add_argument('--events', type=Path, default=None)
    s.add_argument('--out-dir', type=Path, required=True); s.add_argument('--key-field', default='sample_id')
    s.add_argument('--cluster-field', default='sample_id'); s.add_argument('--text-heads', type=Path, default=None)
    s.add_argument('--n-neg', type=int, default=N_NEG); s.add_argument('--device', default='cpu')
    m = sp.add_parser('summarize'); m.add_argument('--run-dir', type=Path, required=True)
    m.add_argument('--heads', type=Path, default=None); m.add_argument('--include-small-n', action='store_true')
    c = sp.add_parser('compare'); c.add_argument('--a', type=Path, required=True); c.add_argument('--b', type=Path, required=True)
    c.add_argument('--heads', type=Path, default=None); c.add_argument('--include-small-n', action='store_true'); c.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == 'score':
        cmd_score(a)
    elif a.cmd == 'summarize':
        r = summarize(a.run_dir, a.heads, a.include_small_n); (a.run_dir / 'summary.json').write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print(json.dumps(r['macro'], ensure_ascii=False))
    else:
        r = compare(a.a, a.b, a.heads, a.include_small_n); a.out.write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print(json.dumps({k: r[k] for k in ('level', 'succ_diff_macro', 'ci95', 'ci_excludes_0', 'succ_a', 'succ_b', 'fpr_a', 'fpr_b')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
