"""Access to EventGeter (semantic event parser, Judge, event extraction), which is maintained in its own repository.

EventWeaver needs EventGeter for the Judge used as action-presence evaluator (eventweaver/evaluation/eventjudge.py) and
for the event-clip window rule of the FrankenMotion rulers. Clone it (docs/DATA.md) and point
EVENTWEAVER_EVENTGETER_ROOT at the checkout (default: <repo>/third_party_src/EventGeter).

EventGeter reads its own EVENTGETER_* locations. Before the first EventGeter module is imported, every one of them that
you have not set is pointed at the corresponding EventWeaver location, so both repositories read the same checkpoints
and data: EVENTGETER_CHECKPOINTS, EVENTGETER_DATA_ROOT, EVENTGETER_MOTION16, EVENTGETER_SMPL_DIR and (if
EVENTWEAVER_SMPL_MODEL is set) EVENTGETER_SMPL_MODEL.

Only the package `eventgeter` is imported from the checkout (sys.path is not extended, so the checkout's other top-level
directories cannot shadow modules of this repository), and every module is checked to come from that checkout.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path

from eventweaver import paths as _paths

URL = 'https://github.com/ZhangYiZ1998/EventGeter'


def eventgeter_root() -> Path:
    v = os.environ.get('EVENTWEAVER_EVENTGETER_ROOT', '').strip()
    return Path(v) if v else _paths.REPO_ROOT / 'third_party_src' / 'EventGeter'


def shared_locations() -> dict:
    """EVENTGETER_* variable -> the EventWeaver location it defaults to."""
    out = {'EVENTGETER_CHECKPOINTS': _paths.asset_dir('extraction').parent,
           'EVENTGETER_DATA_ROOT': _paths.data_root(),
           'EVENTGETER_MOTION16': _paths.motion16_dir(),
           'EVENTGETER_SMPL_DIR': _paths.smpl_dir()}
    model = os.environ.get('EVENTWEAVER_SMPL_MODEL', '').strip()
    if model:
        out['EVENTGETER_SMPL_MODEL'] = model
    return out


def _check_origin(mod, root: Path) -> None:
    if not Path(mod.__file__).resolve().is_relative_to(root):
        raise RuntimeError(f'{mod.__name__} was imported from {mod.__file__}, not from the EventGeter checkout {root} '
                           '(EVENTWEAVER_EVENTGETER_ROOT)')


def _load_package():
    root = eventgeter_root().resolve()
    pkg = sys.modules.get('eventgeter')
    if pkg is None:
        init = root / 'eventgeter' / '__init__.py'
        if not init.is_file():
            raise FileNotFoundError(f'EventGeter not found at {root} (expected eventgeter/__init__.py): clone {URL} there '
                                    'or set EVENTWEAVER_EVENTGETER_ROOT to your checkout, see docs/DATA.md')
        for k, v in shared_locations().items():
            os.environ.setdefault(k, str(v))
        spec = importlib.util.spec_from_file_location('eventgeter', init, submodule_search_locations=[str(init.parent)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules['eventgeter'] = pkg
        try:
            spec.loader.exec_module(pkg)
        except BaseException:
            sys.modules.pop('eventgeter', None)
            raise
    _check_origin(pkg, root)
    return root


def module(name: str):
    """Import an EventGeter module from the checkout, e.g. module('eventgeter.extraction.cli')."""
    if name != 'eventgeter' and not name.startswith('eventgeter.'):
        raise ValueError(f'not an EventGeter module: {name}')
    root = _load_package()
    mod = importlib.import_module(name)
    _check_origin(mod, root)
    return mod
