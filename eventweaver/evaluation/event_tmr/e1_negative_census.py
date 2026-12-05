"""Subset of the paper's e1_negative_census.py used by event-level TMR scoring: LOCO, LOWER, MIX, MOT, OPP, PART_RATIO, SIDE_J, SIDE_RATIO, TRANS_MIN, TURN, TURN_MIN, UPPER, VERT_MIN, WORDS, acting_parts, kin_direction, load, travel."""

from __future__ import annotations
import re
from pathlib import Path
import numpy as np
from eventweaver.evaluation.event_tmr import body_frame as RG

from eventweaver import paths as _paths


MOT = _paths.motion16_dir()   # HumanML3D motion16 (EventGeter's scripts/build_motion16.py)


OPP = {'forward': 'backward', 'backward': 'forward', 'left': 'right', 'right': 'left', 'up': 'down', 'down': 'up',
       'clockwise': 'counterclockwise', 'counterclockwise': 'clockwise'}


WORDS = {'forward': r'\bforwards?\b', 'backward': r'\b(backwards?|back)\b', 'left': r'\bleft\b', 'right': r'\bright\b',
         'up': r'\b(up|upwards?|upward)\b', 'down': r'\b(down|downwards?)\b',
         'clockwise': r'\bclockwise\b', 'counterclockwise': r'\b(counter-?clockwise|anti-?clockwise)\b'}


MIX = re.compile(r'back and forth|forth and back|forward and back|backward and forward|left and right|right and left|'
                 r'side to side|up and down|down and up|to and fro|back-and-forth', re.I)


LOCO = {'walk', 'step', 'run', 'jog', 'jump', 'hop', 'move', 'come', 'go', 'stumble', 'pace', 'shuffle', 'march',
        'stride', 'skip', 'crawl', 'sprint', 'leap', 'slide', 'lunge', 'stroll', 'shift', 'strut', 'sneak', 'creep'}


TURN = {'turn', 'spin', 'rotate', 'pivot', 'twist', 'face', 'swivel'}


UPPER = {'hand', 'arm', 'elbow', 'forearm', 'shoulder'}


LOWER = {'leg', 'foot', 'knee', 'ankle'}


SIDE_J = {'upper': (20, 21), 'lower': (10, 11)}       # (SMPL-left, SMPL-right) wrists / feet


TRANS_MIN, TURN_MIN, VERT_MIN, SIDE_RATIO, PART_RATIO = 0.20, 30.0, 0.15, 1.5, 2.0


def load(c):
    s, e = c['clip']
    # the clip's physical motion: motion_source_id when present (mirrored clips), else sample_id
    sid = c.get('motion_source_id', c['sample_id'])
    return np.load(MOT / f"{sid}.npy", mmap_mode='r')[s:e + 1, :22, :3].astype(np.float64)


def travel(p, j):
    rel = p[:, j] - p[:, 0]
    return float(np.linalg.norm(np.diff(rel, axis=0), axis=1).sum())


def acting_parts(sl):
    bp = sl.get('body_parts') or []
    bp = bp if isinstance(bp, list) else [bp]
    return [x for x in bp if x != sl.get('target')]


def kin_direction(p, verb, val, parts):
    """Return (rule_name, agrees_with_value: bool|None). None = rule exists but evidence unclear."""
    L0 = RG.across(p[:1])[0].copy(); L0[1] = 0; L0 /= np.linalg.norm(L0)
    f0 = np.cross(L0, RG.UP)
    if val in ('left', 'right', 'clockwise', 'counterclockwise') and verb in TURN:
        f = RG.facing(p); ang = np.unwrap(np.arctan2(f[:, 0], f[:, 2])); d = np.degrees(ang[-1] - ang[0])
        if abs(d) < TURN_MIN: return 'turn_yaw', None
        # d > 0 = counterclockwise seen from above (rotation about +y) = turning toward the person's own left.
        # observer convention (decision A): text 'left' = toward the person's own RIGHT -> d < 0
        # clockwise / counterclockwise are bound to right / left (measured on the labels: clockwise has the sign of right in 0.846 of cases).
        want = {'left': d < 0, 'right': d > 0, 'clockwise': d > 0, 'counterclockwise': d < 0}[val]
        return 'turn_yaw', bool(want)
    if verb in LOCO and val in ('forward', 'backward', 'left', 'right'):
        disp = p[-1, 0] - p[0, 0]; disp[1] = 0
        fw, lat = float(disp @ f0), float(disp @ L0)
        if val in ('forward', 'backward'):
            if abs(fw) < TRANS_MIN or abs(fw) < abs(lat): return 'root_fwd', None
            return 'root_fwd', (fw > 0) == (val == 'forward')
        if abs(lat) < TRANS_MIN or abs(lat) < abs(fw): return 'root_lat', None
        return 'root_lat', (lat < 0) == (val == 'left')       # observer convention: text left = own right = -L
    if val in ('up', 'down'):
        if set(parts) & UPPER or verb in {'raise', 'lift', 'lower', 'reach', 'put', 'place', 'drop', 'extend'}:
            dh = p[-1, [20, 21], 1] - p[0, [20, 21], 1]; dz = float(dh[np.argmax(np.abs(dh))])   # larger-moving wrist
            rule = 'wrist_height'
        else:
            dz = float(p[-1, 0, 1] - p[0, 0, 1]); rule = 'root_height'
        if abs(dz) < VERT_MIN: return rule, None
        return rule, (dz > 0) == (val == 'up')
    return 'none', None
