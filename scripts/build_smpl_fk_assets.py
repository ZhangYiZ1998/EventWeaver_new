#!/usr/bin/env python3
"""Build smpl_fk_assets.npz (22 body joints: parent indices and rest-pose bone offsets) from YOUR SMPL neutral model.

The six-part VAE trainer uses it for its forward-kinematics diagnostics. It is derived from the SMPL model, so it is
not redistributed here: download SMPL yourself (https://smpl.is.tue.mpg.de) and run this script once.
offsets[j] = J[j] - J[parent[j]] with J = J_regressor @ v_template computed in float64, stored as float32.
usage: python scripts/build_smpl_fk_assets.py [--smpl <SMPL_NEUTRAL.pkl|.npz>] [--out <file>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eventweaver import paths as _paths  # noqa: E402
from eventweaver.motion.smpl_tools import load_smpl_model  # noqa: E402

N_BODY = 22


def build(model: dict) -> dict:
    J = np.asarray(model['J_regressor'], dtype=np.float64) @ np.asarray(model['v_template'], dtype=np.float64)
    parents = np.asarray(model['parents'], dtype=np.int64)[:N_BODY].copy()
    parents[0] = -1
    offsets = np.zeros((N_BODY, 3), dtype=np.float64)
    offsets[1:] = J[1:N_BODY] - J[parents[1:]]
    return {'parents': parents, 'rest_offsets': offsets.astype(np.float32)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smpl', type=Path, default=None, help='SMPL neutral model; default: found under EVENTWEAVER_SMPL_DIR')
    ap.add_argument('--out', type=Path, default=_paths.smpl_dir() / 'smpl_fk_assets.npz')
    a = ap.parse_args()
    fk = build(load_smpl_model(a.smpl))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **fk)
    print(f'wrote {a.out}: parents {fk["parents"].shape}, rest_offsets {fk["rest_offsets"].shape}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
