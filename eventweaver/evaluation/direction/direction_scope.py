#!/usr/bin/env python3
"""**Scope** of the direction slot, classified per verb in advance (by lexical knowledge, not by word-order heuristics).

Problem: the value of the `direction` slot can describe three different things, with entirely different rules:
  * `WHOLE`  -- whole body: root displacement or body heading. Rule = displacement / turning branch of `direction_rule` (validated).
               **Only locomotion (WHOLE_LOCO) and orientation (WHOLE_ORIENT)**, to keep the definition uniform.
  * `POSTURE`-- posture: direction = where the torso leans / the centre of mass sinks (lean / bend / sit ...); the root neither translates nor turns =>
               not "root displacement or body heading", not measurable by the whole-body rule, always indeterminate.
  * `LIMB`   -- limb: displacement of an end effector (wrist / ankle / knee) relative to the body. Rule = limb branch (not part of this release).
  * `GAZE`   -- head / gaze direction (look / glance / stare / watch / scan). **Neither rule applies**, always indeterminate.
  * `AMBIG`  -- both readings are common for the verb; the attribution must be decided per event (parser provenance). Until then always indeterminate.
  * verbs not listed -> `UNKNOWN`, always indeterminate (no guessing).

v2.3: 64 unknown verbs and the new macro verbs of the newer parser export were classified.
The classification follows the lexical semantics of the verb (what the direction word modifies linguistically), **not data statistics**, so it does not change with the corpus version.
Each group below states its reason; for individual debatable verbs the comments say why they went to AMBIG instead of a hard assignment.

**LIMB directions are suspended from checking and evaluation** (`LIMB_DIRECTION_SUSPENDED`).
Reason: the direction slot of these verbs currently contains many parser problems (particle pick_up:up 1,085, locative phrase `in front of` 520,
word form `back` 346, ...), so the slot itself is unreliable. Until the parser is fixed:
  * `route()` always returns `'none'` for LIMB (neither the limb rule nor cleaning);
  * on the evaluation side, every test unit organised by direction (real GT opposite pairs / eligibility tables / counterfactual evaluation) must first pass
    `assert_direction_eval_scope()` -- a non-WHOLE verb raises an exception.
The limb rule is not connected and not part of this release.

This module only answers "which rule applies to this direction". It does **not** fix wrong slot attribution by the parser:
when the slot value of a whole-body verb is taken over by a limb phrase (`walk forward with arms down` -> slot = down),
the verb class says WHOLE although the value comes from the limb => a **separate mask** is needed, see `is_masked_p9()`.
"""
from __future__ import annotations

import re
from typing import Literal

Scope = Literal['WHOLE', 'POSTURE', 'LIMB', 'GAZE', 'AMBIG', 'UNKNOWN']

# LIMB direction slots are unreliable (parser problems); checking and evaluation are suspended; set back to False and re-evaluate once the parser is fixed.
LIMB_DIRECTION_SUSPENDED = True

# ---------------------------------------------------------------- WHOLE (= the direction is root displacement or body heading)
#   (a) locomotion: direction = where the root goes;
#   (b) orientation: direction = which way the body turns.
# v2.2: the former (c) "whole-body posture" moved out of WHOLE -- its direction is torso lean / centre of mass, not root displacement or heading,
#   which is inconsistent with the definition (measured: 113 horizontal posture directions in the evaluation pool, GT indeterminate 0.628).
#   For stumble / trip / fall the direction is **where the body actually goes** (the root really moves) => locomotion.
WHOLE_LOCO = {
    'walk', 'step', 'run', 'jog', 'pace', 'march', 'stride', 'strut', 'sprint', 'stroll', 'creep', 'sneak',
    'crawl', 'skip', 'hop', 'leap', 'jump', 'slide', 'shuffle', 'dart', 'rush', 'wander', 'veer', 'zag',
    'swim', 'waltz', 'dance', 'come', 'go', 'climb', 'descend', 'drift', 'reverse', 'dodge', 'paddle',
    'stumble', 'trip', 'fall',      # v2.2 moved from posture: the direction of stumbling / tripping / falling = where the body goes
    # v2.3: all ways of moving, the root really moves
    'lunge', 'sidestep', 'side-step', 'stagger', 'limp', 'cartwheel', 'strafe', 'saunter', 'hurry', 'proceed',
    'spring', 'trot', 'tiptoe', 'waddle', 'moonwalk', 'dash', 'skate', 'shimmy', 'dribble', 'lumber', 'arc',
}
WHOLE_ORIENT = {'turn', 'pivot', 'spin', 'swivel', 'face', 'twist', 'circle', 'curve',
                'twirl'}   # v2.3: turning in place, like spin
WHOLE = WHOLE_LOCO | WHOLE_ORIENT

# ---------------------------------------------------------------- POSTURE (not WHOLE, indeterminate)
# direction = where the torso leans / the centre of mass sinks (no root translation or turn); not measurable by the whole-body rule.
POSTURE = {
    'sit', 'stand_up', 'stand', 'squat', 'crouch', 'kneel', 'duck', 'lay', 'lie', 'rise', 'bend', 'lean',
    'bow', 'tilt', 'arch', 'dip', 'rock', 'sway', 'bob', 'balance', 'brace', 'recover', 'relax', 'rest',
    'stay', 'stop', 'pose', 'land', 'struggle', 'flip', 'roll_body',
    'bounce',   # `bounce up and down` = the whole body bounces up and down
    'tip',      # `tip forward / tip over` = the whole body leans forward / falls over
    # v2.3: macro verbs of the newer parser (posture and its changes, like sit/squat/kneel/crouch/stand)
    'stand_still', 'sit_down', 'squat_down', 'kneel_down', 'crouch_down', 'sit_still', 'crouch_still', 'maintain_pose',
    # v2.3: get down / get back up = posture change; straighten up / hunch / slouch / stoop = torso; wobble like sway
    'get', 'get_up', 'straighten', 'hunch', 'slouch', 'stoop', 'wobble',
}

# ---------------------------------------------------------------- evaluation scope of vertical directions
# vertical (up/down) is **evaluated only for "moving with a change of height"**: up/down of walk/step/climb/run ... (stairs, climbing).
# not evaluated where the verb itself carries up/down:
#   * jumping jump/hop/leap/skip -- a jump necessarily goes up then down, the up of `jump up` comes with the verb; measured: 0.703 of 145 jump:up are jumps in place
#     (median peak 0.31 m, net -0.02 m), and only 10 of 2,010 jump/hop/leap in the corpus mention a landing place (step, box, ...);
#   * posture (POSTURE, not WHOLE since v2.2) -- sit is down, stand up is up; windows often contain sitting down and getting up again.
#     Extremum detection would be possible, but these verbs carry a fixed up/down meaning, so there is no need to check it;
#   * descend / fall -- fixed meaning down (fall is locomotion since v2.2, its vertical direction is still not evaluated);
#   * orientation -- up/down is unrelated to turning.
JUMP_LIKE = {'jump', 'hop', 'leap', 'skip', 'spring'}   # v2.3 added spring (`springs forward` = leap)
VERTICAL_EVAL_VERBS = WHOLE_LOCO - JUMP_LIKE - {'descend', 'fall', 'cartwheel'}   # v2.3: the up/down of a cartwheel comes with the motion
VERTICAL_VALUES = ('up', 'down')

# ---------------------------------------------------------------- LIMB
# reason: the direction modifies an end effector (hand / arm / leg / foot) relative to the body; the root may not move at all.
LIMB = {
    # raise / lower / extend (vertical and horizontal)
    'raise', 'lift', 'lower', 'extend', 'reach', 'drop', 'hold', 'carry', 'cradle', 'prop', 'spread', 'curl',
    # pick up / put down (hands taking objects up / down)
    'pick_up', 'pick', 'put', 'place', 'pour', 'scoop', 'collect', 'open', 'tie', 'press',
    # swings and strikes
    'swing', 'wave', 'punch', 'jab', 'strike', 'hit', 'slap', 'swat', 'swipe', 'sweep', 'thrust', 'chop',
    'kick', 'stomp', 'knock', 'pound', 'slam', 'bat', 'block', 'attack', 'fight', 'karate', 'flap', 'flex',
    # throwing and catching
    'throw', 'toss', 'pitch', 'catch', 'launch', 'propel',
    # grasping / contact
    'grab', 'clutch', 'touch', 'tap', 'poke', 'pet', 'stroke', 'rub', 'scrub', 'brush', 'wash', 'wipe',
    'clean', 'stir', 'write', 'draw', 'strum', 'cut', 'jerk', 'wiggle', 'shake', 'cross', 'point',
    'gesture', 'show', 'bring', 'help', 'build', 'use', 'scan_hand',
    'hang',     # `arms hang down` = the arms hang down
    'clap',     # two-hand motion
    # v2.3: the direction modifies hand / foot or the held object (`return hand down`, `sets item to the left`, `lets it down`)
    'return', 'set', 'let', 'drink', 'release', 'stamp', 'scratch', 'stick', 'check',
}

# ---------------------------------------------------------------- GAZE
# reason: direction = head / gaze direction. Neither root displacement nor end-effector displacement => neither rule applies.
GAZE = {'look', 'glance', 'stare', 'watch', 'scan', 'face_gaze',
        'nod'}   # v2.3: `nod his head forward` = head motion

# ---------------------------------------------------------------- AMBIG
# reason: both readings are common for the verb; the attribution must be decided per event. A hard assignment would be systematically wrong, so always indeterminate.
AMBIG = {
    'move',      # `move forward` (whole body) vs `move his right arm forward` (limb) -- tens to hundreds of each in the data
    'push',      # `push forward` (advance / push an object) vs `push their hands forward`
    'pull',      # `pull backward` (whole body) vs `pull the arm back`
    'stretch',   # `stretch upward` (whole-body stretch) vs `stretch their arm forward`
    'roll',      # `roll forward` (whole-body roll) vs `roll their arms forward`
    'take',      # `take a step backward` (whole body) vs `take it up` (hand)
    'pass',      # `pass to the left` (moving / passing an object)
    'change', 'switch', 'exercise', 'swing_body',
    'drag',     # `drag backward` (dragging oneself backwards) vs `drag their hand down`
    # v2.3: rotate (whole body vs upper body / arm), shift (step aside vs weight shift), continue (the direction belongs to an omitted action),
    #       box (punch vs footwork), shove (like push), work (unclear meaning), pop (whole body springs up vs foot pops up)
    'rotate', 'shift', 'continue', 'box', 'shove', 'work', 'pop',
}
# v2.3: the direction word is really a particle of the verb, the slot value is not a direction (`backs up` means moving backwards, but the slot is up) => deliberately unclassified, stays UNKNOWN.
#       Used only in documentation and check assertions; scope_of does not read it.
PARTICLE_ONLY = {'back', 'warm', 'slow', 'loosen', 'limber'}
_ALL_SCOPED = (WHOLE_LOCO, WHOLE_ORIENT, POSTURE, LIMB, GAZE, AMBIG)
assert not any(a & b for i, a in enumerate(_ALL_SCOPED) for b in _ALL_SCOPED[i + 1:]), 'the verb lists of the scopes must be disjoint'
assert not PARTICLE_ONLY & set().union(*_ALL_SCOPED), 'PARTICLE_ONLY must not appear in any scope'

_LIMB_WORD = re.compile(
    r'\b(hand|hands|arm|arms|elbow|elbows|forearm|forearms|shoulder|shoulders|wrist|wrists|'
    r'leg|legs|foot|feet|knee|knees|ankle|ankles|finger|fingers|palm|palms)\b', re.I)
_DIR_PAT = {'forward': r'forwards?', 'backward': r'backwards?|back', 'left': r'left', 'right': r'right',
            'up': r'up|upwards?|upward', 'down': r'down|downwards?'}


def scope_of(verb: str) -> Scope:
    """Verb -> scope of the direction slot. Verbs not listed are UNKNOWN (no guessing)."""
    v = (verb or '').lower()
    if v in WHOLE:
        return 'WHOLE'
    if v in POSTURE:
        return 'POSTURE'
    if v in LIMB:
        return 'LIMB'
    if v in GAZE:
        return 'GAZE'
    if v in AMBIG:
        return 'AMBIG'
    return 'UNKNOWN'


def is_masked_p9(verb: str, value: str, text: str) -> bool:
    """**Temporary mask** for wrong slot attribution by the parser: a whole-body verb, but the slot word directly follows a limb word
    (`walk forward with arms down` -> slot = down from arms down) => the slot value is untrustworthy and marked indeterminate.

    Measured size (the three splits of the event annotations, one convention): of 15,815 whole-body verbs with a direction value,
    **129 (0.0082)** hit, of which **16** have hard evidence (the main verb's own front/back word is still in the text
    but not in the slot; by verb walk 14 / bend 1 / stand 1).
    This is a parser problem; it is masked here and should be fixed at the source.
    This is an approximation by text adjacency. If the parser exposed the **source span** of the direction, it should instead check directly
    "does the source span lie inside a limb phrase", which is more precise than this function.
    """
    if scope_of(verb) != 'WHOLE' or value not in _DIR_PAT:
        return False
    toks = (text or '').lower().replace(',', ' ').split()
    dm = [k for k, w in enumerate(toks) if re.fullmatch(_DIR_PAT[value], w.strip('.'))]
    lm = [k for k, w in enumerate(toks) if _LIMB_WORD.fullmatch(w.strip('.'))]
    return bool(dm and lm and any(0 < dm[0] - k <= 2 for k in lm))


def route(verb: str, value: str, text: str = '') -> tuple[str, str]:
    """Returns (which rule, reason). `'none'` means indeterminate."""
    sc = scope_of(verb)
    if sc == 'WHOLE':
        if is_masked_p9(verb, value, text):
            return 'none', 'P9 mask: whole-body verb but the slot value comes from a limb phrase (wrong slot attribution by the parser)'
        if value in VERTICAL_VALUES and (verb or '').lower() not in VERTICAL_EVAL_VERBS:
            return 'none', 'vertical not checked: the verb itself carries up/down (jumping / posture / descend) or is unrelated to up/down'
        return 'whole', 'verb is in the whole-body direction class'
    if sc == 'LIMB':
        if LIMB_DIRECTION_SUSPENDED:
            return 'none', 'LIMB direction suspended (the direction slots of this class are contaminated by parser problems; not checked, not evaluated)'
        return 'limb', 'verb is in the limb direction class'
    if sc == 'POSTURE':
        return 'none', 'posture: the direction is torso lean / centre of mass, not root displacement or body heading'
    if sc == 'GAZE':
        return 'none', 'head / gaze direction, neither rule applies'
    if sc == 'AMBIG':
        return 'none', 'both readings are common for the verb; needs attribution from the parser'
    return 'none', f'verb not classified ({verb})'


class DirectionScopeError(ValueError):
    """An evaluation unit contains a verb whose direction may not be evaluated."""


def direction_eval_allowed(verb: str, value: str | None = None) -> bool:
    """Whether a direction may enter the evaluation.
    * only WHOLE verbs: LIMB is suspended (`LIMB_DIRECTION_SUSPENDED`); AMBIG / GAZE / UNKNOWN are indeterminate anyway
  (AMBIG cannot tell whole body from limb, i.e. it may be LIMB).
    * for up/down values the verb must also be in `VERTICAL_EVAL_VERBS`. `value=None` checks only the verb level."""
    sc = scope_of(verb)
    ok = sc == 'WHOLE' or (sc == 'LIMB' and not LIMB_DIRECTION_SUSPENDED)
    if ok and value in VERTICAL_VALUES and sc == 'WHOLE':
        ok = (verb or '').lower() in VERTICAL_EVAL_VERBS
    return ok


def assert_direction_eval_scope(units) -> None:
    """Hard gate on the evaluation side: every test unit organised by direction must satisfy `direction_eval_allowed`.
    Elements of `units` are verb strings or `(verb, value)` (value may be a pair 'a|b', each checked).
    Disallowed units raise an exception listing them -- no silent filtering; filtering must be done explicitly by the caller."""
    bad = set()
    for u in units:
        if isinstance(u, str):
            if not direction_eval_allowed(u):
                bad.add(u)
            continue
        verb, value = u
        vals = [None] if value in (None, '*') else str(value).split('|')
        for v in vals:
            if not direction_eval_allowed(verb, v):
                bad.add(f'{verb}:{v}' if v else verb)
    if bad:
        raise DirectionScopeError(
            f'direction evaluation units contain disallowed units {sorted(bad)}: LIMB directions are suspended, '
            f'POSTURE/AMBIG/GAZE/UNKNOWN are indeterminate, vertical only for moving-with-height-change verbs (VERTICAL_EVAL_VERBS). Filter with direction_eval_allowed first.')
