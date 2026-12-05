#!/usr/bin/env python3
"""Test-set generation of a routing-ablation checkpoint (part-latent +EventWeaver backbone).

Wraps scripts/generate_part_latent.py: the e1 adapter gets the same routing as in training (train.install_adapter),
everything else (caption pool, batch layout, per-batch seeds batch_seed(seed, batch, ids), CFG 3, 50 sampling steps,
VAE decoding) is the unchanged generation. A plan made here with --seed K pairs sample by sample with the caption-only
(b0) and full-model (e1, mode E11) plans that scripts/generate_part_latent.py prepare writes with the same seed.

    python experiments/routing_ablation/generate.py prepare --route-mode E10 --checkpoint <best_ema.pt> --seed 0 --run <dir>
    python experiments/routing_ablation/generate.py run --plan <dir>/plan.json [--device cuda]

The paper scores the six arms B0, F0, E00, E10, E01, E11 over generation seeds 0..19 with the six pairs
F0-B0, E00-F0, E10-E00, E01-E00, E11-E10, E11-E01 (experiments/routing_ablation/README.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

ABLATION_MODES = ('F0', 'E00', 'E10', 'E01')
ORIGIN = 'Oracle/GT-derived Condition (reference-assisted); event routing ablation {mode}'


def prepare(a):
    import generate_part_latent as G
    from experiments.routing_ablation import train as W
    if a.route_mode not in ABLATION_MODES:
        raise SystemExit(f'--route-mode must be one of {ABLATION_MODES} (E11 and B0 use scripts/generate_part_latent.py)')
    W.install_adapter(a.route_mode)
    G.prepare(a.run, {'e1': a.checkpoint}, a.seed, a.batch_size)
    plan_path = Path(a.run).resolve() / 'plan.json'
    p = json.loads(plan_path.read_text())
    p['arms']['e1']['condition_origin'] = ORIGIN.format(mode=a.route_mode)
    p['route_ablation'] = dict(mode=a.route_mode, files_sha256=W.own_sha())
    G.write_json(plan_path, p)


def run(a):
    import generate_part_latent as G
    from experiments.routing_ablation import train as W
    p = json.loads(Path(a.plan).read_text())
    ra = p.get('route_ablation')
    if not ra or ra.get('mode') not in ABLATION_MODES:
        raise SystemExit('not a routing-ablation plan (prepare it with experiments/routing_ablation/generate.py)')
    if ra['files_sha256'] != W.own_sha():
        raise SystemExit('routing-ablation sources changed after the plan was written')
    W.install_adapter(ra['mode'])
    G.run(Path(a.plan), 'e1', a.device)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('prepare', help='write a routing-ablation generation plan')
    a1.add_argument('--route-mode', required=True, choices=ABLATION_MODES)
    a1.add_argument('--checkpoint', type=Path, required=True, help='best_ema.pt of experiments/routing_ablation/train.py')
    a1.add_argument('--seed', type=int, default=0, help='generation seed (the paper uses 0..19)')
    a1.add_argument('--batch-size', type=int, default=32)
    a1.add_argument('--run', type=Path, required=True)
    a2 = sub.add_parser('run', help='generate the plan')
    a2.add_argument('--plan', type=Path, required=True)
    a2.add_argument('--device', default='cuda')
    a = ap.parse_args()
    prepare(a) if a.cmd == 'prepare' else run(a)
