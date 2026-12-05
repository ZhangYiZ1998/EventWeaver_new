#!/usr/bin/env python3
"""Direction rule v2 -- merged, generic, three-valued.

Replaces the first version (`kin_direction`). The four defects of v1 and how v2 fixes them:

| v1 | problem (measured) | v2 |
|---|---|---|
| front/back and left/right judged by separate branches, thresholds on **components** | a 45-degree diagonal displacement of 0.28 m has components of about 0.20 m each => **possibly neither passes => false "indeterminate"** | one rule: **magnitude + direction angle**. Magnitude >= threshold; angle within +-45 deg agrees, beyond +-135 deg contradicts, in between indeterminate |
| **last minus first frame** displacement projected onto the **initial** heading | distorted by curved paths (a 180-degree return projects to ~0; measured synthetic control -0.03 m vs summed 1.80 m) | **per-frame sum of the heading-local relative quantities** of the 141-D representation (eventweaver/motion/repr141.py), no heading reconstruction |
| branch chosen by a **verb whitelist** `TURN` | walk / jog / run sent to the displacement branch: 0.63-0.67 of their events turn >= 30 deg, their median net lateral displacement is only 0.14-0.16 m, 60% below threshold | **branch chosen by the event's own amount of turning**, no verb list (a generic method, no per-verb configuration). If both branches decide, their intersection is used; a conflict gives indeterminate with a flag |
| up/down used a verb whitelist `{raise, lift, lower, ...}` to choose wrist or root | per-verb configuration again | **root height `[140]` always** (the whole-body direction rule measures the whole body; limbs in `body_parts` are mostly accompanying descriptions from slot filling, e.g. `walk up stairs use their arms` once measured the wrist height). The old per-part routing is kept as `vertical_source='parts'`, unused |

Three values (v1's `None` was overloaded; v2 separates them):
  * `agree`        -- the motion agrees with the direction in the text;
  * `contradict`   -- the motion is opposite to the text (angle >= 135 deg, or opposite turning sign);
  * `indeterminate` -- insufficient evidence (magnitude too small / angle in the middle band / the branches conflict / the word form itself is ambiguous).
    **Indeterminate is not contradict**; they must be handled separately.

Two additional outputs:
  * `flags.reciprocating` -- back-and-forth motion along the direction within the window (net displacement / path < 0.5, path >= 0.40 m, turning < 30 deg).
    **Independent of the left/right sign convention** (absolute values in numerator and denominator).
  * `flags.wordform_ambiguous_back` -- the direction word of the text is only `back` (not `backward(s)`). Measured:
    for walk/run/turn, `back` is opposite to the motion in 0.90 of cases (= "walk back" rather than "walk backwards"), for step only 0.21
    => **a rule by word form alone is wrong**, so this module only marks the direction slot as indeterminate without changing the verdict.

Left/right sign convention: text "left" = the observer's left = **the person's own right**.
This bit **cannot be determined by mirror self-consistency** (a global flip is equally consistent); it was confirmed manually once; see the `FACING_SIGN` / `LEFT_IS_OWN_RIGHT` comments.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Literal, Sequence

import numpy as np

S_DHEAD, S_VEL, I_HEIGHT = slice(126, 132), slice(138, 140), 140
UPPER = {'hand', 'arm', 'elbow', 'forearm', 'shoulder', 'wrist'}
LOWER = {'leg', 'foot', 'knee', 'ankle'}
J_WRIST, J_ANKLE = (20, 21), (10, 11)

# thresholds -- frozen; re-checked on the train split only:
#   forward contradiction rate at 0.15/0.20/0.30 m = 0.027/0.027/0.025 (insensitive); left/right turning 20/30/45 deg: left 0.308/0.300/0.281, right 0.259/0.247/0.238;
#   vertical 0.10/0.15/0.20 m: up 0.115/0.100/0.077, down 0.143/0.130/0.111; mass of the middle band of forward angles 0.028.
#   Evaluations report the main thresholds plus the two neighbouring sets of `SENSITIVITY`; conclusions must not depend on the threshold.
TRANS_MIN_M = 0.20
TURN_MIN_DEG = 30.0
VERT_MIN_M = 0.15
ANGLE_AGREE_DEG = 45.0          # |d theta| <= 45 deg => agree
ANGLE_CONTRA_DEG = 135.0        # |d theta| >= 135 deg => contradict
# sensitivity: evaluations report the three rates under these two neighbouring threshold sets as well.
SENSITIVITY = {'trans_min': (0.15, 0.30), 'turn_min': (20.0, 45.0), 'vert_min': (0.10, 0.20)}
RECIP_MAX = 0.5
RECIP_PATH_MIN_M = 0.40
# heading swing threshold: if max-min of the heading within the window reaches this value, "direction relative to the own heading" is itself not well defined.
# measured: events with net turning < 30 deg but swing >= 60 deg make up 0.0217, and on such windows "last-minus-first projection" and "per-frame sum"
# can have opposite signs. Only flagged, the verdict is unchanged.
SWING_UNSTABLE_DEG = 60.0

# [126:132] of the 141-D representation are per-frame increments of the heading **removal** angle => their sum has the opposite sign of the accumulated facing turn.
# measured: correlation -0.9964 (test) / -0.9957 (train).
FACING_SIGN = -1.0
# Global convention; mirror self-consistency cannot determine it (a flip is equally consistent); changing it flips every left/right verdict.
LEFT_IS_OWN_RIGHT = True

OPP = {'forward': 'backward', 'backward': 'forward', 'left': 'right', 'right': 'left',
       'up': 'down', 'down': 'up', 'clockwise': 'counterclockwise', 'counterclockwise': 'clockwise'}
# expected direction angle of the body-frame displacement theta = atan2(lateral, forward), in degrees. Lateral axis +x = `across` = the person's own left.
_OWN_LEFT_DEG = 90.0
EXPECT_DEG = {'forward': 0.0, 'backward': 180.0,
              'left': -_OWN_LEFT_DEG if LEFT_IS_OWN_RIGHT else _OWN_LEFT_DEG,
              'right': _OWN_LEFT_DEG if LEFT_IS_OWN_RIGHT else -_OWN_LEFT_DEG}
# turning: positive accumulated facing turn = counter-clockwise seen from above in data coordinates = turning to the person's own left. Text left = own right => expected negative.
# clockwise / counter-clockwise are **bound to right / left**, without a separate sign:
#   measured on labels -- with |turn| >= 30 deg: left negative 0.722, right positive 0.767, clockwise positive 0.846 (n=285), counterclockwise negative 0.889 (n=72)
#   => in the annotations clockwise has the sign of right and counterclockwise that of left (= the natural English usage "turning left is counter-clockwise").
#   An older table gave left and clockwise the same sign, with contradiction rates of 0.84-0.86 for clockwise / counter-clockwise.
#   This is also the first external anchor of the global sign: motions labelled clockwise are counter-clockwise in data coordinates => the stored motion mirrors what the annotators saw,
#   the same cause as "text left = SMPL right". With the binding, flipping LEFT_IS_OWN_RIGHT flips all four values together, always consistent internally.
_TURN_LEFT = -1.0 if LEFT_IS_OWN_RIGHT else 1.0
EXPECT_TURN_SIGN = {'left': _TURN_LEFT, 'right': -_TURN_LEFT,
                    'counterclockwise': _TURN_LEFT, 'clockwise': -_TURN_LEFT}

Verdict = Literal['agree', 'contradict', 'indeterminate']
TRANSLATIONAL = ('forward', 'backward', 'left', 'right')
VERTICAL = ('up', 'down')
ANGULAR_ONLY = ('clockwise', 'counterclockwise')
SUPPORTED = TRANSLATIONAL + VERTICAL + ANGULAR_ONLY


@dataclass
class Evidence:
    net_lat_m: float          # sum of lateral velocity (+ = the person's own left)
    net_fw_m: float           # sum of forward velocity
    norm_m: float             # magnitude of the net body-frame displacement
    angle_deg: float          # atan2(lateral, forward)
    path_lat_m: float
    path_fw_m: float
    recip_lat: float          # |net| / path, independent of the left/right sign
    recip_fw: float
    net_turn_deg: float       # facing convention (FACING_SIGN applied)
    path_turn_deg: float      # sum |d yaw|, total heading rotation within the window
    heading_swing_deg: float  # max-min of the accumulated heading, i.e. how far the body frame swings within the window
    vert_dz_m: float
    vert_rule: str
    n_frames: int


def _rot6d_yaw(d6: np.ndarray) -> np.ndarray:
    """[126:132] -> per-frame yaw increments (radians). 6D = the first two **rows** of the rotation matrix;
    the first row of R_y(theta) = (cos theta, 0, sin theta) => theta = atan2(M[0,2], M[0,0])."""
    a = np.asarray(d6, dtype=np.float64)
    a1, a2 = a[..., :3], a[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    # the row vectors b1,b2,b3 are the first three rows of the matrix (b3 = cross product of the first two) => M[0,2]=b1[2], M[0,0]=b1[0]
    del b3
    return np.arctan2(b1[..., 2], b1[..., 0])


def evidence(feat141: np.ndarray, parts: Sequence[str] = (), vertical_source: str = 'root') -> Evidence:
    """All evidence quantities of a 141-D clip. `parts` = the parsed executing parts (`body_parts - target`).

    `vertical_source`: 'root' (default) = vertical always from the root height `[140]`, **the whole rule depends only on 141-D**;
    'parts' = the old per-part routing (upper limbs use the wrist height, lower limbs the ankle height; the caller passes joint_dz), unused."""
    assert vertical_source in ('root', 'parts'), vertical_source
    f = np.asarray(feat141, dtype=np.float64)
    assert f.ndim == 2 and f.shape[1] == 141, f'expected (T,141), got {f.shape}'
    v = f[:, S_VEL]
    lat, fw = float(v[:, 0].sum()), float(v[:, 1].sum())
    plat, pfw = float(np.abs(v[:, 0]).sum()), float(np.abs(v[:, 1]).sum())
    dy = _rot6d_yaw(f[:, S_DHEAD])
    turn = FACING_SIGN * float(np.degrees(dy.sum()))
    cum = FACING_SIGN * np.degrees(np.cumsum(dy))
    path_turn = float(np.degrees(np.abs(dy).sum()))
    swing = float(cum.max() - cum.min())
    ps = {str(x).lower() for x in parts} if vertical_source == 'parts' else set()
    if ps & UPPER:
        rule, js = 'wrist_height', J_WRIST
    elif ps & LOWER:
        rule, js = 'ankle_height', J_ANKLE
    else:
        rule, js = 'root_height', None
    if js is None:                                   # the root height is given directly by [140], no integration
        dz = float(f[-1, I_HEIGHT] - f[0, I_HEIGHT])
    else:
        dz = float('nan')                            # needs joint positions, passed via evaluate(..., joint_dz=)
    return Evidence(net_lat_m=lat, net_fw_m=fw, norm_m=float(np.hypot(lat, fw)),
                    angle_deg=float(np.degrees(np.arctan2(lat, fw))),
                    path_lat_m=plat, path_fw_m=pfw,
                    recip_lat=abs(lat) / max(plat, 1e-9), recip_fw=abs(fw) / max(pfw, 1e-9),
                    net_turn_deg=turn, path_turn_deg=path_turn, heading_swing_deg=swing,
                    vert_dz_m=dz, vert_rule=rule, n_frames=int(f.shape[0]))


def _angle_band(delta_deg: float) -> Verdict:
    d = abs((delta_deg + 180.0) % 360.0 - 180.0)
    if d <= ANGLE_AGREE_DEG:
        return 'agree'
    if d >= ANGLE_CONTRA_DEG:
        return 'contradict'
    return 'indeterminate'


def _translational(ev: Evidence, value: str, trans_min: float) -> tuple[Verdict, str]:
    if ev.norm_m < trans_min:
        return 'indeterminate', f'norm {ev.norm_m:.3f} m < {trans_min}'
    return _angle_band(ev.angle_deg - EXPECT_DEG[value]), f'angle Δ{ev.angle_deg - EXPECT_DEG[value]:+.1f}°'


def _angular(ev: Evidence, value: str, turn_min: float) -> tuple[Verdict, str]:
    if abs(ev.net_turn_deg) < turn_min:
        return 'indeterminate', f'|turn| {abs(ev.net_turn_deg):.1f}° < {turn_min}'
    ok = np.sign(ev.net_turn_deg) == EXPECT_TURN_SIGN[value]
    return ('agree' if ok else 'contradict'), f'turn {ev.net_turn_deg:+.1f}°'


def _vertical(ev: Evidence, value: str, vert_min: float, joint_dz: float | None) -> tuple[Verdict, str]:
    dz = ev.vert_dz_m if joint_dz is None else float(joint_dz)
    if not np.isfinite(dz):
        return 'indeterminate', f'{ev.vert_rule} needs joint positions (joint_dz not given)'
    if abs(dz) < vert_min:
        return 'indeterminate', f'|dz| {abs(dz):.3f} m < {vert_min} ({ev.vert_rule})'
    return ('agree' if (dz > 0) == (value == 'up') else 'contradict'), f'{ev.vert_rule} dz {dz:+.3f} m'


BACK_ONLY = re.compile(r'(?<!\w)back(?!ward)(?!\w)', re.I)
BACKWARD = re.compile(r'\bbackwards?\b', re.I)


def evaluate(feat141: np.ndarray, value: str, *, parts: Sequence[str] = (), text: str | None = None,
             joint_dz: float | None = None, trans_min: float = TRANS_MIN_M,
             turn_min: float = TURN_MIN_DEG, vert_min: float = VERT_MIN_M,
             vertical_source: str = 'root') -> dict:
    """Direction verdict of one event. Returns verdict / branch / reason / evidence / flags.

    Branches are chosen **by the event's own quantities**, not by the verb:
      * forward/backward: displacement branch only (turning does not express front/back);
      * left/right: both displacement and turning branches -- both decide and agree => agree/contradict (higher confidence);
        both decide but conflict => indeterminate + `flags.branch_conflict`; only one decides => use it;
      * up/down: vertical branch (root height by default; with `vertical_source='parts'` wrist/ankle by executing part);
      * clockwise/counterclockwise: turning branch only.
    """
    assert value in SUPPORTED, f'unsupported value {value!r} (supported {SUPPORTED})'
    ev = evidence(feat141, parts, vertical_source)
    flags: dict[str, bool] = {}
    if value in ('left', 'right'):
        flags['reciprocating'] = bool(ev.recip_lat < RECIP_MAX and ev.path_lat_m >= RECIP_PATH_MIN_M
                                      and abs(ev.net_turn_deg) < turn_min)
    elif value in ('forward', 'backward'):
        flags['reciprocating'] = bool(ev.recip_fw < RECIP_MAX and ev.path_fw_m >= RECIP_PATH_MIN_M)
    else:
        flags['reciprocating'] = False
    flags['unstable_heading'] = bool(ev.heading_swing_deg >= SWING_UNSTABLE_DEG)
    if text is not None and value == 'backward':
        flags['wordform_ambiguous_back'] = bool(BACK_ONLY.search(text) and not BACKWARD.search(text))
    else:
        flags['wordform_ambiguous_back'] = False

    if flags['wordform_ambiguous_back']:
        # the text alone cannot tell "walk back" from "walk backwards" => the direction slot of this event cannot serve as ground truth
        return {'verdict': 'indeterminate', 'branch': 'none', 'reason': 'wordform_ambiguous_back (P8)',
                'evidence': asdict(ev), 'flags': flags}

    if value in VERTICAL:
        v, why = _vertical(ev, value, vert_min, joint_dz)
        return {'verdict': v, 'branch': ev.vert_rule, 'reason': why, 'evidence': asdict(ev), 'flags': flags}
    if value in ANGULAR_ONLY:
        v, why = _angular(ev, value, turn_min)
        return {'verdict': v, 'branch': 'turn', 'reason': why, 'evidence': asdict(ev), 'flags': flags}
    if value in ('forward', 'backward'):
        v, why = _translational(ev, value, trans_min)
        return {'verdict': v, 'branch': 'translation', 'reason': why, 'evidence': asdict(ev), 'flags': flags}

    tv, tw = _translational(ev, value, trans_min)
    av, aw = _angular(ev, value, turn_min)
    if tv != 'indeterminate' and av != 'indeterminate':
        if tv == av:
            return {'verdict': tv, 'branch': 'translation+turn', 'reason': f'{tw}; {aw}',
                    'evidence': asdict(ev), 'flags': flags}
        flags['branch_conflict'] = True
        return {'verdict': 'indeterminate', 'branch': 'translation+turn',
                'reason': f'branches conflict: displacement {tv} ({tw}) vs turning {av} ({aw})',
                'evidence': asdict(ev), 'flags': flags}
    if tv != 'indeterminate':
        return {'verdict': tv, 'branch': 'translation', 'reason': tw, 'evidence': asdict(ev), 'flags': flags}
    if av != 'indeterminate':
        return {'verdict': av, 'branch': 'turn', 'reason': aw, 'evidence': asdict(ev), 'flags': flags}
    return {'verdict': 'indeterminate', 'branch': 'translation+turn', 'reason': f'{tw}; {aw}',
            'evidence': asdict(ev), 'flags': flags}
