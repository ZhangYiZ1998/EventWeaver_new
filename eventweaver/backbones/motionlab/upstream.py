"""Locate the patched MotionLab checkout used by the MotionLab backbones.

MotionLab's code is not redistributed here. ``scripts/fetch_motionlab.sh`` clones https://github.com/Diouo/MotionLab.git at commit
8b2f7b3 and applies ``third_party/motionlab/eventweaver_motionlab.patch`` (one modified denoiser file and one new
file). The checkout lives in ``third_party_src/MotionLab`` unless ``EVENTWEAVER_MOTIONLAB_ROOT`` points elsewhere.
"""
from __future__ import annotations

import sys
from pathlib import Path

from eventweaver import paths as _paths

URL = 'https://github.com/Diouo/MotionLab.git'
PIN = '8b2f7b35ae57bb0a7ef5985e6479148f5adcb11d'
PATCH = _paths.REPO_ROOT / 'third_party' / 'motionlab' / 'eventweaver_motionlab.patch'


def root() -> Path:
    return _paths._env_path('EVENTWEAVER_MOTIONLAB_ROOT', _paths.REPO_ROOT / 'third_party_src' / 'MotionLab')


def add_to_path() -> Path:
    """Append the checkout to sys.path (after everything else) and check that ``rfmotion`` resolves to it."""
    r = root().resolve()
    if not (r / 'rfmotion/models/architectures/verb_lora.py').is_file():   # a file added by the patch
        raise FileNotFoundError(f'No patched MotionLab checkout at {r}; run scripts/fetch_motionlab.sh')
    if str(r) not in sys.path:
        sys.path.append(str(r))
    import rfmotion
    if not Path(rfmotion.__file__).resolve().is_relative_to(r):
        raise ImportError(f'rfmotion was imported from {rfmotion.__file__}, not from {r}')
    return r
