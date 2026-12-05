"""Locations used by the FrankenMotion annotation-substitution experiment (paper Section 5b and Appendix I).

Every location can be overridden by an environment variable:
  EVENTWEAVER_FRANKENMOTION_ROOT  upstream FrankenMotion checkout at the pinned commit (scripts/fetch_frankenmotion.sh)
  EVENTWEAVER_FRANKENSTEIN        FrankenStein dataset as downloaded from the FrankenMotion release (annotations/,
                                  text_embeddings/); contains annotations/annotations.json and annotations/splits/*.txt
  EVENTWEAVER_AMASS               AMASS root with one directory per subset (SMPL+H G .npz files)
  EVENTWEAVER_FM_WORK             outputs of this experiment (141D data, label adapters, text caches, runs)
"""
from __future__ import annotations

import os
from pathlib import Path

from eventweaver.paths import REPO_ROOT

FPS = 30.0


def _env(name: str, default: Path) -> Path:
    v = os.environ.get(name, '').strip()
    return Path(v) if v else default


def frankenmotion_root() -> Path:
    return _env('EVENTWEAVER_FRANKENMOTION_ROOT', REPO_ROOT / 'third_party_src' / 'FrankenMotion')


def frankenstein_dir() -> Path:
    return _env('EVENTWEAVER_FRANKENSTEIN', REPO_ROOT / 'datasets' / 'frankenstein')


def amass_dir() -> Path:
    return _env('EVENTWEAVER_AMASS', REPO_ROOT / 'datasets' / 'amass')


def work_dir() -> Path:
    return _env('EVENTWEAVER_FM_WORK', REPO_ROOT / 'datasets' / 'frankenmotion_substitution')


def annotations() -> dict:
    import json
    return json.loads((frankenstein_dir() / 'annotations' / 'annotations.json').read_text())


def split_ids(split: str) -> list[str]:
    return [l.strip() for l in (frankenstein_dir() / 'annotations' / 'splits' / f'{split}.txt').read_text().splitlines() if l.strip()]
