"""Paired comparison of generation banks with the paper's evaluators (one generation seed), and the summary over
generation seeds (paper Tables 2 and 3: mean and sample standard deviation over 20 seeds).

compare (one seed; CPU): for every arm NAME=bank.npz
    sequence_tmr (whole-sequence TMR, base + adapt test)       -> long_<name>/
    eventjudge score --level seq + summarize (action presence) -> judge_<name>/
    export_events (event clips cut from the bank)               -> events_<name>/
  for every pair EV-BASE (EV = with EventWeaver, BASE = without)
    paired_sequence                                             -> long_compare_<ev>_<base>.json
    eventjudge compare                                          -> judge_compare_<ev>_<base>.json
  over all arms
    event_tmr.eval_generated (two event-level rulers, --pair)  -> event_tmr/
    direction.run (kinematic direction agreement)               -> direction.json
  Every evaluator runs in a fresh process; finished stages leave a receipt in receipts/ and are skipped when the
  command is unchanged. The summary is comparison.json (+ status.json).
  The two banks of a pair must come from paired generation runs: when both banks sit in <run>/<arm>/bank.npz next to a
  <run>/plan.json (as written by the generation scripts), the caption pool, batch split, batch seeds and generation seed
  must be identical; banks without plan.json need --seed and are recorded as unverified.

aggregate (many seeds, one pair): reads the comparison.json of every run directory and reports, per metric,
  n / mean / std (ddof = 1) / min / max over seeds, the paired difference, and the number of seeds whose 95% bootstrap
  interval excludes 0 (event-level metrics: both rulers must exclude 0 on the same side; their difference is the mean
  over the two rulers). The JSON is also the input of experiments/human_study/make_tables.py --automatic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from eventweaver import paths

PAIR_KEYS = ('rows_sha256', 'batches_sha256', 'seed', 'batch_size', 'n', 'pool_rows_sha256')
NAME_RE = re.compile(r'[A-Za-z0-9_]+')
EV_LEVEL = {'ev_R01': 'R01_g64', 'ev_R03': 'R03_g64', 'ev_MMDist': 'MMDist_l2norm', 'ev_FID': 'FID_vs_GT', 'ev_Diversity': 'Diversity',
            'ev_direction': 'direction_acc_bidirectional', 'ev_side': 'side_acc_bidirectional', 'ev_manner': 'manner_acc_bidirectional',
            'ev_dir_lr': 'direction[left/right]_acc_bidirectional', 'ev_dir_fb': 'direction[fwd_bwd]_acc_bidirectional',
            'ev_dir_ud': 'direction[up/down]_acc_bidirectional'}
EV_PAIRED = {k: v for k, v in EV_LEVEL.items() if k not in ('ev_FID', 'ev_Diversity', 'ev_R03')}


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(p: Path, obj):
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + '\n')
    tmp.replace(p)


def sha(p: Path):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ compare
def key(label):
    return label.lower()


def pkey(ev, base):
    return f'{key(ev)}_{key(base)}'


def stages(arms: dict, pairs: list, out: Path, split: str, text_heads: Path):
    m = lambda mod: [sys.executable, '-m', mod]  # noqa: E731
    long_split = [f'base_{split}', f'adapt_{split}']
    st = []

    def add(name, cmd, products):
        st.append(dict(name=name, command=[str(c) for c in cmd], products=[str(p) for p in products]))
    for label, bank in arms.items():
        d = out / f'long_{key(label)}'
        add(f'long_{key(label)}', m('eventweaver.evaluation.sequence_tmr') + ['--split', *long_split, '--bank', bank, '--out-dir', d],
            [d / 'result.json', d / 'emb.npz'])
    for ev, base in pairs:
        o = out / f'long_compare_{pkey(ev, base)}.json'
        add(f'long_compare_{pkey(ev, base)}', m('eventweaver.evaluation.paired_sequence') + ['--a', out / f'long_{key(ev)}', '--b', out / f'long_{key(base)}',
            '--split', *long_split, '--name', f'{ev}-{base}', '--out', o], [o])
    for label, bank in arms.items():
        d = out / f'judge_{key(label)}'
        add(f'judge_{key(label)}', m('eventweaver.evaluation.eventjudge') + ['score', '--level', 'seq', '--bank', bank, '--text-heads', text_heads,
            '--key-field', 'sample_key', '--cluster-field', 'source_group_id', '--device', 'cpu', '--out-dir', d],
            [d / 'run_meta.json', d / 'events.jsonl', d / 'negatives.jsonl'])
        add(f'judge_summary_{key(label)}', m('eventweaver.evaluation.eventjudge') + ['summarize', '--run-dir', d], [d / 'summary.json'])
    for ev, base in pairs:
        o = out / f'judge_compare_{pkey(ev, base)}.json'
        add(f'judge_compare_{pkey(ev, base)}', m('eventweaver.evaluation.eventjudge') + ['compare', '--a', out / f'judge_{key(ev)}',
            '--b', out / f'judge_{key(base)}', '--out', o], [o])
    for label, bank in arms.items():
        d = out / f'events_{key(label)}'
        add(f'events_{key(label)}', m('eventweaver.evaluation.export_events') + ['--split', split, '--bank', bank, '--out-dir', d],
            [d / 'bank.npz', d / 'mapping.jsonl', d / 'export_meta.json'])
    arm_args = [x for label in arms for x in ('--arm', f'{label}={out / f"events_{key(label)}" / "bank.npz"}')]
    pair_args = [x for ev, base in pairs for x in ('--pair', f'{ev}-{base}')]
    add('event_tmr', m('eventweaver.evaluation.event_tmr.eval_generated') + ['--split', split, *arm_args, *pair_args, '--out-dir', out / 'event_tmr'],
        [out / 'event_tmr' / 'summary.json'])
    add('direction', m('eventweaver.evaluation.direction.run') + [*arm_args, '--out', out / 'direction.json'], [out / 'direction.json'])
    return st


def generation_info(bank: Path):
    """Generation run of a bank written by the generation scripts: <run>/plan.json and <run>/<arm>/DONE.json."""
    run = bank.parent.parent
    info = {'bank': str(bank), 'run': None, 'plan': None}
    if (run / 'plan.json').is_file():
        p = json.loads((run / 'plan.json').read_text())
        info.update(run=str(run), plan={k: p[k] for k in PAIR_KEYS if k in p}, plan_sha256=sha(run / 'plan.json'))
    if (bank.parent / 'DONE.json').is_file():
        d = json.loads((bank.parent / 'DONE.json').read_text())
        info['done'] = {k: d[k] for k in ('bank_sha256', 'n', 'all_finite', 'checkpoint_sha256', 'generator_sha256') if k in d}
    return info


def pairing(gen: dict, ev: str, base: str, seed):
    pe, pb = gen[ev]['plan'], gen[base]['plan']
    if pe is None or pb is None:
        if seed is None:
            raise SystemExit(f'{ev}-{base}: a bank has no generation plan.json next to it; give --seed (pairing then unverified)')
        return {'seed': seed, 'plan_verified': False}
    bad = [k for k in PAIR_KEYS if pe.get(k) != pb.get(k)]
    if bad or 'seed' not in pe:
        raise SystemExit(f'{ev}-{base}: generation runs are not paired (differ in {bad or ["seed missing"]})')
    if seed is not None and seed != pe['seed']:
        raise SystemExit(f'--seed {seed} differs from the generation seed {pe["seed"]} of the plans')
    return {**{k: pe[k] for k in PAIR_KEYS if k in pe}, 'plan_verified': True}


def run_stages(st: list, out: Path, threads: int):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1', OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               PYTHONPATH=os.pathsep.join([str(paths.REPO_ROOT)] + [x for x in env.get('PYTHONPATH', '').split(os.pathsep) if x]))
    (out / 'logs').mkdir(exist_ok=True)
    (out / 'receipts').mkdir(exist_ok=True)
    for i, s in enumerate(st):
        receipt = out / 'receipts' / f'{i:02d}_{s["name"]}.json'
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old['command'] != s['command'] or not all(Path(p).exists() for p in s['products']):
                raise SystemExit(f'{receipt}: stage command or products changed since it finished; use a new --out-dir')
            continue
        write_json(out / 'status.json', dict(utc=utc(), status='running', stage=s['name'], completed_stages=i, total_stages=len(st)))
        print(json.dumps(dict(utc=utc(), stage=s['name'])), flush=True)
        with (out / 'logs' / f'{i:02d}_{s["name"]}.out').open('w') as log:
            rc = subprocess.run(s['command'], cwd=paths.REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc:
            write_json(out / 'status.json', dict(utc=utc(), status='failed', stage=s['name'], exit_code=rc, completed_stages=i, total_stages=len(st)))
            raise SystemExit(f'stage {s["name"]} failed (exit {rc}); see {out / "logs"}')
        missing = [p for p in s['products'] if not Path(p).exists()]
        if missing:
            raise SystemExit(f'stage {s["name"]} finished without {missing}')
        write_json(receipt, dict(utc=utc(), command=s['command'], products=s['products']))


def compare(a):
    arms = {}
    for spec in a.arm:
        if '=' not in spec:
            raise SystemExit('--arm expects NAME=bank.npz')
        name, bank = spec.split('=', 1)
        if not NAME_RE.fullmatch(name) or name == 'GT' or name in arms:
            raise SystemExit(f'arm name {name!r}: letters, digits and underscores only, unique, not GT')
        arms[name] = Path(bank).resolve()
        if not arms[name].is_file():
            raise SystemExit(f'{bank} does not exist')
    pairs = []
    for spec in a.pair:
        ev, _, base = spec.partition('-')
        if ev not in arms or base not in arms or ev == base:
            raise SystemExit(f'--pair {spec}: expected EV-BASE with two defined arm names')
        pairs.append((ev, base))
    if not pairs:
        raise SystemExit('give at least one --pair EV-BASE')
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    gen = {label: generation_info(bank) for label, bank in arms.items()}
    pair_info = {f'{ev}-{base}': pairing(gen, ev, base, a.seed) for ev, base in pairs}
    heads = a.text_heads or paths.data_root() / 'evaluation_inputs' / f'long_{a.split}_text_heads.jsonl'
    st = stages(arms, pairs, out, a.split, heads)
    plan = dict(schema='eventweaver.comparison.v1', split=a.split, arms={k: str(v) for k, v in arms.items()},
                pairs=[f'{e}-{b}' for e, b in pairs], pairing=pair_info, generation=gen, stages=st)
    if (out / 'plan.json').exists():
        old = json.loads((out / 'plan.json').read_text())
        if {k: old[k] for k in ('arms', 'pairs', 'split', 'stages')} != {k: plan[k] for k in ('arms', 'pairs', 'split', 'stages')}:
            raise SystemExit(f'{out} holds a different comparison; use a new --out-dir')
    else:
        write_json(out / 'plan.json', dict(plan, created_utc=utc()))
    run_stages(st, out, a.threads)
    labels = list(arms)
    rd = lambda p: json.loads((out / p).read_text())  # noqa: E731
    summary = dict(utc=utc(), status='comparison_complete', pairs=plan['pairs'], pairing=pair_info, generation=gen,
                   sequence={l: rd(f'long_{key(l)}/result.json') for l in labels},
                   sequence_paired={f'{e}-{b}': rd(f'long_compare_{pkey(e, b)}.json') for e, b in pairs},
                   judge={l: rd(f'judge_{key(l)}/summary.json') for l in labels},
                   judge_paired={f'{e}-{b}': rd(f'judge_compare_{pkey(e, b)}.json') for e, b in pairs},
                   event_tmr=rd('event_tmr/summary.json'), direction=rd('direction.json'))
    write_json(out / 'comparison.json', summary)
    write_json(out / 'status.json', dict(utc=utc(), status='comparison_complete', completed_stages=len(st), total_stages=len(st)))
    print(json.dumps({'comparison': str(out / 'comparison.json'), 'pairs': plan['pairs']}))
    return 0


# ------------------------------------------------------------------ aggregate
def stats(values: dict):
    v = list(values.values())
    n = len(v)
    mean = sum(v) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else None
    return dict(n=n, mean=mean, std=std, min=min(v), max=max(v), values=values)


def excludes0(ci):
    return ci[0] > 0 or ci[1] < 0


def read_comparison(d: Path):
    d = Path(d)
    st = json.loads((d / 'status.json').read_text())
    if st['status'] != 'comparison_complete' or st['completed_stages'] != st['total_stages']:
        raise SystemExit(f'{d}: comparison not complete')
    return json.loads((d / 'comparison.json').read_text())


def paired_entry(c, field, ev, base):
    """Paired result of EV-BASE (keyed by the pair name; comparison.json files written before multi-pair runs key it by EV)."""
    return c[field][f'{ev}-{base}'] if f'{ev}-{base}' in c[field] else c[field][ev]


def arm_metrics(d: Path, c: dict, label: str):
    """Per-arm metrics of one arm label of a comparison run."""
    g = c['sequence'][label]['gen']
    L = json.loads((Path(d) / 'event_tmr' / 'summary.json').read_text())['level'][label]
    return dict(seq_R01=g['retrieval']['t2m_R01_g64']['mean'], seq_R03=g['retrieval']['t2m_R03_g64']['mean'],
                seq_MMDist=g['MMDist_l2norm'], seq_FID=g['FID_vs_gt'], seq_Diversity=g['Diversity'],
                **{k: L[v]['mean'] for k, v in EV_LEVEL.items()},
                judge_succ=c['judge'][label]['macro']['succ'], judge_fpr=c['judge'][label]['macro']['fpr'],
                dir_agree=c['direction']['settings']['main']['rates'][label]['agree'])


def pair_metrics(d: Path, c: dict, ev: str, base: str):
    """Paired differences EV - BASE of one comparison run and whether each 95% interval excludes 0."""
    if f'{ev}-{base}' not in c['pairs']:
        raise SystemExit(f'{d}: pairs are {c["pairs"]}, no {ev}-{base}')
    rulers = sorted((Path(d) / 'event_tmr').glob('eval_ruler_*.json'))
    if len(rulers) != 2:
        raise SystemExit(f'{d}: expected 2 event-level rulers, found {len(rulers)}')
    rp = [json.loads(r.read_text())['paired'][f'{ev}_minus_{base}'] for r in rulers]
    paired, ci = {}, {}
    for k, v in EV_PAIRED.items():
        paired[k] = sum(r[v]['mean'] for r in rp) / len(rp)
        ci[k] = all(r[v]['ci95'][0] > 0 for r in rp) or all(r[v]['ci95'][1] < 0 for r in rp)
    dp = c['direction']['settings']['main']['paired_agree'][f'{ev}_minus_{base}']
    sp, jp = paired_entry(c, 'sequence_paired', ev, base), paired_entry(c, 'judge_paired', ev, base)
    for k, val, c95 in (('dir_agree', dp['mean'], dp['ci95']), ('seq_gt_cos', sp['gt_cos']['diff'], sp['gt_cos']['ci95']),
                        ('seq_text_cos', sp['text_cos']['diff'], sp['text_cos']['ci95']), ('judge_succ', jp['succ_diff_macro'], jp['ci95'])):
        paired[k] = val
        ci[k] = excludes0(c95)
    return paired, ci


def read_run(d: Path, ev: str, base: str):
    """Per-arm metrics, paired differences and 'interval excludes 0' flags of one comparison run for the pair EV-BASE."""
    d = Path(d)
    c = read_comparison(d)
    paired, ci = pair_metrics(d, c, ev, base)
    level = {arm: arm_metrics(d, c, arm) for arm in (base, ev)}
    return c['pairing'][f'{ev}-{base}']['seed'], level, paired, ci, c.get('generation', {})


def aggregate(pair: str, runs):
    ev, _, base = pair.partition('-')
    per = {}
    for d in runs:
        seed, level, paired, ci, gen = read_run(d, ev, base)
        if seed in per:
            raise SystemExit(f'seed {seed} appears twice: {per[seed]["dir"]} and {d}')
        per[seed] = dict(dir=str(d), level=level, paired=paired, ci=ci,
                         banks={a: {k: (gen.get(a) or {}).get(k) for k in ('bank_sha256', 'bank')} for a in (base, ev)})
    seeds = sorted(per)
    out = dict(pair=pair, seeds=seeds, n_seeds=len(seeds), runs={s: per[s]['dir'] for s in seeds},
               banks={s: per[s]['banks'] for s in seeds}, level={}, paired={},
               note='std = sample standard deviation (ddof 1); event-level paired differences are the mean over the two rulers, '
                    'and n_seeds_ci_excludes_0 counts seeds whose intervals exclude 0 on the same side for both rulers')
    for arm in (base, ev):
        out['level'][arm] = {k: stats({s: per[s]['level'][arm][k] for s in seeds}) for k in per[seeds[0]]['level'][arm]}
    for k in per[seeds[0]]['paired']:
        out['paired'][k] = dict(stats({s: per[s]['paired'][k] for s in seeds}), n_seeds_ci_excludes_0=sum(per[s]['ci'][k] for s in seeds))
    return out


def markdown(o):
    f = lambda x: '-' if x is None else f'{x:.3f}'  # noqa: E731
    ev, base = o['pair'].split('-')
    lines = [f'### {o["pair"]} ({o["n_seeds"]} generation seeds: {o["seeds"]})', '',
             f'| metric | {base} mean ± sd | {ev} mean ± sd | paired difference mean ± sd | seeds with CI excluding 0 |', '|---|---|---|---|---|']
    for k in o['level'][base]:
        p = o['paired'].get(k)
        pd = f'{p["mean"]:+.3f} ± {f(p["std"])}' if p else ''
        pc = f'{p["n_seeds_ci_excludes_0"]}/{o["n_seeds"]}' if p else ''
        lines.append(f'| {k} | {f(o["level"][base][k]["mean"])} ± {f(o["level"][base][k]["std"])} | '
                     f'{f(o["level"][ev][k]["mean"])} ± {f(o["level"][ev][k]["std"])} | {pd} | {pc} |')
    for k in ('seq_gt_cos', 'seq_text_cos'):
        p = o['paired'][k]
        lines.append(f'| {k} (paired only) | | | {p["mean"]:+.4f} ± {f(p["std"])} | {p["n_seeds_ci_excludes_0"]}/{o["n_seeds"]} |')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('compare', help='score one generation seed')
    c.add_argument('--arm', action='append', required=True, metavar='NAME=BANK', help='bank.npz of one arm (repeat)')
    c.add_argument('--pair', action='append', default=[], metavar='EV-BASE', help='paired difference EV minus BASE (repeat)')
    c.add_argument('--out-dir', type=Path, required=True)
    c.add_argument('--split', choices=['val', 'test'], default='test')
    c.add_argument('--seed', type=int, default=None, help='generation seed; only for banks without a generation plan.json')
    c.add_argument('--text-heads', type=Path, default=None, help='default: <data root>/evaluation_inputs/long_<split>_text_heads.jsonl')
    c.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    g = sp.add_parser('aggregate', help='summarise one pair over generation seeds')
    g.add_argument('--pair', required=True, metavar='EV-BASE')
    g.add_argument('--runs', nargs='+', type=Path, required=True, help='comparison directories, one per generation seed')
    g.add_argument('--out', type=Path, default=None)
    g.add_argument('--md', type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'compare':
        return compare(a)
    o = aggregate(a.pair, a.runs)
    if a.out:
        write_json(a.out, o)
    md = markdown(o)
    if a.md:
        a.md.write_text(md + '\n')
    print(md)
    return 0


if __name__ == '__main__':
    sys.exit(main())
