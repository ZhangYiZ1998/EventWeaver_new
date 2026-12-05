"""Statistics shared by the generation-comparison scorers: answer -> method mapping, item bootstrap, Gwet AC1.
"""
import numpy as np


NB, SEED = 2000, 0


WORSE = {'A_worse': 'B', 'B_worse': 'A'}   # 'A is clearly worse' = B wins


def to_arm(it, v):
    """A / B -> EW / CO (by the side that shows the EventWeaver output on this item); A_worse / B_worse are first
    turned into the winning side; other answers are returned unchanged."""
    v = WORSE.get(v, v)
    if v in ('A', 'B'):
        return 'EW' if v == it['ew_side'] else 'CO'
    return v


def boot(vals, rng):
    if not vals:
        return {'value': None, 'ci95': None, 'n': 0}
    v = np.asarray(vals, float); bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(NB)]
    return {'value': float(v.mean()), 'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], 'n': len(v)}


def ac1(per):
    P, ny, n = [], 0, 0
    for lab in per:
        k = len(lab); y = sum(lab); m = k - y; P.append((y * (y - 1) + m * (m - 1)) / (k * (k - 1))); ny += y; n += k
    if not P:
        return None
    pa = float(np.mean(P)); pi = ny / n; pe = 2 * pi * (1 - pi)
    return (pa - pe) / (1 - pe) if pe < 1 else None
