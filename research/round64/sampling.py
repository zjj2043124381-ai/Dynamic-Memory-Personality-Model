"""TIMSS paired-PSU sensitivity for fixed, pre-scored individual losses.

One country and one analysis roster per call. Input records contain no IDs.
JKZONE and JKREP index the two sampling units in each stratum, not schools
to be bootstrapped individually. The sampling design and total student
weight come from TIMSS 2023 Methods and Procedures, ch. 13, pp. 13.3–4,
and the TIMSS 2023 Longitudinal Technical Report, section 5.

The design variance is conditional on the supplied policy, scores and
roster. It excludes training, model selection, imputation, censoring and
allocation uncertainty. Estimates are descriptive sensitivities only.
"""
from math import fsum, hypot, isfinite, sqrt
from numbers import Real

import numpy as np


_METRICS = ("mean", "harm", "tail5", "tail_gap", "coverage")


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected a finite real number")
    value = float(value)
    if not isfinite(value):
        raise ValueError("nonfinite design input or loss")
    return value


def _tail(values, order, weights, mass):
    """Mean of the largest fractional 5% of the paired weight mass."""
    w = weights[order]
    start = np.empty_like(w)
    start[0] = 0.
    np.cumsum(w[:-1], out=start[1:])
    # Split the boundary person. Empty and zero-weight cells receive no mass.
    part = np.clip(mass-start, 0., w)
    return float(np.sum(values[order]*(part/mass)))


def jrr(rows, *, epsilon=0.0):
    """Summarize (zone, unit, weight, left, right) records, one per person.

    Use a positive integer JKZONE and JKREP in {0,1}. Supply the entire
    roster. For an unobserved or out-of-domain loss pass None, not zero.
    Coverage uses total weight. The other four outcomes are conditional
    on both losses being observed. Positive left-minus-right means harm.
    tail5 is the tail of paired differences. tail_gap subtracts separately
    ranked left and right tails. Only harm uses the optional tie tolerance.

    Missing PSUs and zero-weight PSUs block design SEs. A paired domain
    may be empty within a PSU if the underlying roster is still present.
    If an entire replicate lacks pairs, coverage alone retains its SE.
    No missing replicate is dropped to produce a smaller variance.
    """
    epsilon = _number(epsilon)
    if epsilon < 0:
        raise ValueError("negative tolerance")
    data = []
    for row in rows:
        zone, unit, weight, left, right = row
        zone, unit, weight = map(_number, (zone, unit, weight))
        if not zone.is_integer() or not 1 <= zone <= 2**53-1:
            raise ValueError("invalid JKZONE")
        if unit not in (0, 1) or weight < 0:
            raise ValueError("invalid JKREP or negative weight")
        a = 0. if left is None else _number(left)
        b = 0. if right is None else _number(right)
        if not isfinite(a-b):
            raise ValueError("loss difference overflows")
        data.append((zone, unit, weight, a, b, left is not None and right is not None))
    zone, unit, w, left, right, pairs = np.asarray(data, float).reshape(-1, 6).T
    paired = pairs.astype(bool)
    zones = np.unique(zone)
    d = left-right
    orders = [np.argsort(-v, kind="stable") for v in (d, left, right)]
    bad = d > epsilon
    total = fsum(w)
    if not isfinite(total*2):
        raise ValueError("weights too large to replicate")

    def estimate(weights):
        out = dict.fromkeys(_METRICS)
        full = float(weights.sum())
        if not full:
            return out
        usable = weights*pairs
        observed = float(usable.sum())
        out["coverage"] = observed/full
        if not observed:
            return out
        mass = .05*observed
        if not mass:
            raise ValueError("weights too small to represent a tail")
        out["mean"] = float(np.sum(d*(usable/observed)))
        out["harm"] = float(usable[bad].sum()/observed)
        tail, a, b = (_tail(values, order, usable, mass)
                      for values, order in zip((d, left, right), orders, strict=True))
        out["tail5"] = tail
        out["tail_gap"] = a-b
        if not all(map(isfinite, out.values())):
            raise ValueError("unrepresentable statistic")
        return out

    point = estimate(w)
    missing = zero = 0
    for z in zones:
        for side in (0, 1):
            cell = w[(zone == z) & (unit == side)]
            if not len(cell):
                missing += 1
            elif not cell.any():
                zero += 1
    reasons = []
    if not total:
        reasons.append("zero_weight")
    if missing:
        reasons.append("missing_psu")
    if zero:
        reasons.append("zero_weight_psu")
    reps = []
    if not reasons:
        for z in zones:
            # Retain the fitted model, roster and policy decisions unchanged.
            inside = zone == z
            for delete in (0, 1):
                mult = np.where(inside, 2.*(unit != delete), 1.)
                reps.append(estimate(w*mult))
    empty = sum(rep["mean"] is None for rep in reps)
    if point["mean"] is None:
        reasons.append("empty_domain")
    elif empty:
        reasons.append("empty_replicate")
    se = dict.fromkeys(_METRICS)
    for k in _METRICS:
        if reps and point[k] is not None and all(rep[k] is not None for rep in reps):
            se[k] = hypot(*(rep[k]-point[k] for rep in reps))/sqrt(2)
    return {
        "status": "BLOCKED" if reasons else "PARTIAL",
        "blocked_by": reasons,
        "counts": {"roster": len(data), "paired": int(paired.sum()),
                   "missing_pair": int((~paired).sum()), "zero_weight": int((w == 0).sum()),
                   "missing_psu": missing, "zero_weight_psu": zero,
                   "empty_replicate": empty},
        "weight": {"total": total, "paired": fsum(w[paired])},
        "zones": len(zones), "replicates": len(reps),
        "estimate": point, "se": se,
    }
