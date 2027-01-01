"""Post hoc R51 mean-loss floors on the realized labels, not executable policies."""
from collections import defaultdict
from math import fsum, isfinite
from numbers import Integral, Real

from .randomization import DOSE, FEE


def ceiling(base, offered, outcomes, blocks):
    """Use the same day-by-bank quotas for four nested oracle comparisons.

    The raw and charged optima each have their own action count. Optional
    assignments may leave slots empty. A free sign still costs the same dose.
    No ranking has access to these labels in the prospective experiment.
    """
    batches = defaultdict(list)
    original = []
    for b, p, y, key in zip(base, offered, outcomes, blocks, strict=True):
        if (not isinstance(key, Integral) or isinstance(key, bool)
                or not isinstance(y, Real) or y not in (0, 1)
                or any(not isinstance(v, Real) or isinstance(v, bool)
                       or not isfinite(v) or not 0 <= v <= 1 for v in (b, p))
                or not DOSE <= b <= 1-DOSE or abs(abs(p-b)-DOSE) > 1e-12):
            raise ValueError("invalid block, probability, dose or outcome")
        b, y = float(b), int(y)
        original.append((b-y)**2)
        # Two alternatives at the same distance, including the unrealized sign.
        h = DOSE if p > b else -DOSE
        fixed = h*(2*(b-y)+h)
        other = -h*(2*(b-y)-h)
        batches[key].append((fixed, min(fixed, other)))
    n = len(original)
    if not n:
        raise ValueError("empty sample")
    start = fsum(original)
    quota = sum(len(v)//4 for v in batches.values())
    result = dict(n=n, blocks=len(batches), quota=quota, dose=DOSE, action_fee=FEE,
                  base_mean=start/n, deployable=False,
                  scope="Post hoc bounds conditional on the labels, batch quotas and proposals.")
    for col, name in enumerate(("fixed", "free")):
        # Additive mean and uniform fee make the k smallest increments optimal.
        pool = []
        for rows in batches.values():
            pool.extend(sorted(row[col] for row in rows)[:len(rows)//4])
        for optional in (False, True):
            raw = [v for v in pool if not optional or v < 0]
            paid = [v for v in pool if not optional or v+FEE < 0]
            result[name+("_optional" if optional else "")] = dict(
                actions=len(raw), mean=(start+fsum(raw))/n, charged_actions=len(paid),
                charged=(start+fsum(paid)+FEE*len(paid))/n)
    return result
