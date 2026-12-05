#!/usr/bin/env python3
"""141-D normalisation of the three rulers: the first 141 dimensions (pure motion) of the shared normalisation artifact
(shared_norm.py, FrankenStein train motion statistics). Dimensions with std < 1e-6 (constant; one of them is 8.4e-17
floating-point noise) get std 1.0, the convention of the 141-D normaliser shipped with the TMR evaluators ($EVENTWEAVER_CHECKPOINTS/evaluators/tmr_normalizer,
where the same dimensions have std exactly 1.0); otherwise tiny deviations of generated motion there would be divided by
eps = 1e-12. Check: the replaced dimensions = the dimensions with std == 1.0 in the TMR normaliser.
Outputs <out>/{mean,std}.pt + MANIFEST.json (input / output sha256).
usage: python -m experiments.frankenmotion_substitution.rulers.normalizer --shared-norm DIR [--out DIR]"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from eventweaver import paths as ewpaths
from experiments.frankenmotion_substitution.rulers import common as C


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--shared-norm', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=C.root() / 'normalizer')
    a = ap.parse_args()
    src, out = a.shared_norm / 'motion_stats', a.out
    assert not out.exists(), f'{out} exists; not overwritten'
    mean, std = torch.load(src / 'mean.pt', weights_only=False)[:141].clone(), torch.load(src / 'std.pt', weights_only=False)[:141].clone()
    const = std < 1e-6
    zero = [int(i) for i in torch.nonzero(const).flatten()]
    assert float(std[~const].min()) > 1e-3, float(std[~const].min())
    std[const] = 1.0
    ref = ewpaths.asset_dir('evaluators') / 'tmr_normalizer'
    rstd = torch.load(ref / 'std.pt', weights_only=False)
    ref_one = [int(i) for i in torch.nonzero(rstd == 1.0).flatten()]
    assert zero == ref_one, (zero, ref_one)
    assert torch.isfinite(mean).all() and (std > 0).all()
    out.mkdir(parents=True)
    torch.save(mean, out / 'mean.pt')
    torch.save(std, out / 'std.pt')
    man = {'source_sha256': {f: sha(src / f) for f in ('mean.pt', 'std.pt')}, 'dims_std0_set_to_1': zero,
           'tmr_normalizer_std1_dims': ref_one, 'outputs': {f: sha(out / f) for f in ('mean.pt', 'std.pt')}}
    (out / 'MANIFEST.json').write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(json.dumps(man, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
