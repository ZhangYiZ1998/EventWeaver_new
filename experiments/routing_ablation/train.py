#!/usr/bin/env python3
"""Training entry of the routing ablation (part-latent +EventWeaver backbone).

Before the +EventWeaver trainer (eventweaver.backbones.part_latent.event_fusion.train) reads its data, the events of
the training and validation sets are rewritten with routing.route_events for --route-mode; everything else (model,
fusion block, optimiser, schedule, EMA, fixed-noise validation, resume, joint caption/event CFG dropout) is the
unchanged trainer. The checkpoint identity (component fingerprint and training contracts) includes the mode and the
sha256 of this directory's files, so a checkpoint of one mode cannot be resumed under another.

    python experiments/routing_ablation/train.py --route-mode {F0,E00,E10,E01,E11} <event_fusion.train arguments>

The paper trains the four ablation modes with the same arguments as the released +EventWeaver model (seed 0,
100k steps, see docs/TRAINING.md); E11 is the released model itself.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OWN_FILES = ('routing.py', 'train.py')


def own_sha():
    return {p: hashlib.sha256((HERE / p).read_bytes()).hexdigest() for p in OWN_FILES}


def _pop_mode(argv):
    if argv.count('--route-mode') != 1:
        raise SystemExit('give --route-mode {F0,E00,E10,E01,E11} exactly once')
    i = argv.index('--route-mode')
    if i + 1 >= len(argv):
        raise SystemExit('--route-mode needs a value')
    return argv[i + 1], argv[:i] + argv[i + 2:]


def routed(mode):
    """(dataset class, component_fingerprint, training_contracts) of the +EventWeaver adapter with routing applied."""
    from experiments.routing_ablation import routing as R
    from eventweaver.backbones.part_latent.event_fusion import baseline as BL
    if mode not in R.MODES:
        raise SystemExit(f'unknown routing mode {mode!r}; allowed: {R.MODES}')
    Orig = BL.BaselineDataset
    if getattr(Orig, '_route_mode', None) is not None:
        raise RuntimeError('routing is already installed in this process')
    orig_fp, orig_contracts = BL.component_fingerprint, BL.training_contracts

    class RoutedFusionDataset(Orig):
        _route_mode = mode

        def __init__(self, unit, split, cache, overfit_n=0):
            super().__init__(unit, split, cache, overfit_n)
            lens = {r['key']: int(r['length']) for r in self.rows}
            if set(lens) != set(self.events):
                raise ValueError('event table and data rows disagree')
            before = sum(map(len, self.events.values()))
            self.events = {k: R.route_events(v, lens[k], mode) for k, v in self.events.items()}
            after = sum(map(len, self.events.values()))
            if after != (0 if mode == 'F0' else before):
                raise ValueError('routing changed the number of events')
            self.coverage['route_events_before'] = before
            self.coverage['route_events_after'] = after

    def component_fingerprint():
        payload = json.dumps(dict(e1=orig_fp(), route_mode=mode, files=own_sha()), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def training_contracts():
        return dict(orig_contracts(), event_route=dict(mode=mode, files=own_sha(),
                                                        schema='eventweaver.d1.event_route_ablation.v1'))
    return RoutedFusionDataset, component_fingerprint, training_contracts


def install_adapter(mode):
    """Install routing on the +EventWeaver adapter module (used by generation); returns the adapter."""
    from eventweaver.backbones.part_latent.event_fusion import baseline as BL
    BL.BaselineDataset, BL.component_fingerprint, BL.training_contracts = routed(mode)
    return BL


def install(mode):
    """Install routing on the +EventWeaver trainer module; returns that module."""
    from eventweaver.backbones.part_latent.event_fusion import train as T
    T.BaselineDataset, T.component_fingerprint, T.training_contracts = routed(mode)
    return T


def main(argv=None):
    mode, rest = _pop_mode(list(sys.argv[1:] if argv is None else argv))
    T = install(mode)
    sys.argv = [sys.argv[0]] + rest
    return T.main()


if __name__ == '__main__':
    sys.exit(main())
