"""Locations of user-provided data and downloaded assets.

Every location can be overridden by an environment variable; the defaults live inside the
repository checkout (see docs/DATA.md and docs/CHECKPOINTS.md).
"""
from __future__ import annotations

import os
from pathlib import Path

PKG = Path(__file__).resolve().parent
REPO_ROOT = PKG.parent


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name, '').strip()
    return Path(v) if v else default


def asset_dir(group: str) -> Path:
    """Downloaded checkpoints and statistics: $EVENTWEAVER_CHECKPOINTS/<group> (default checkpoints/<group>)."""
    return _env_path('EVENTWEAVER_CHECKPOINTS', REPO_ROOT / 'checkpoints') / group


def data_root() -> Path:
    """Prepared training/evaluation data (default datasets/eventweaver): datasets/, inputs/, splits/ as built by
    the data scripts (see docs/DATA.md)."""
    return _env_path('EVENTWEAVER_DATA_ROOT', REPO_ROOT / 'datasets' / 'eventweaver')


def file_sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_fingerprint(directory: Path) -> str:
    """sha256 over (relative path, sha256) of every .py / .json / .yaml file below directory."""
    import hashlib
    directory = Path(directory)
    items = sorted((p.relative_to(directory).as_posix(), file_sha256(p)) for p in directory.rglob('*')
                   if p.is_file() and p.suffix in ('.py', '.json', '.yaml') and '__pycache__' not in p.parts)
    return hashlib.sha256(repr(items).encode()).hexdigest()


def motion16_dir() -> Path:
    """Per-sample motion16 arrays built from HumanML3D (default datasets/HumanML3D/motion16)."""
    return _env_path('EVENTWEAVER_MOTION16', REPO_ROOT / 'datasets' / 'HumanML3D' / 'motion16')


def smpl_dir() -> Path:
    """Directory holding the SMPL body model you downloaded yourself (default datasets/smpl)."""
    return _env_path('EVENTWEAVER_SMPL_DIR', REPO_ROOT / 'datasets' / 'smpl')
