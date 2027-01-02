"""R83 score-only and context models. Do not pass test targets to predictions."""
from collections import defaultdict
from math import exp, fsum, isfinite, sqrt
from statistics import fmean, pstdev
import sys

import numpy as np

from . import source

ARMS = ("dual", "logit", "joint", "spline", "rich", "peer", "prior", "half",
        "learned", "single", "midpoint", "sham")
SIMPLE = ("logit", "joint", "spline", "rich", "peer", "prior")
LEARN = ("dual", "learned", "single", "sham")
BUDGET = .008


def _limit(x, low=.005, high=.995):
    return min(high, max(low, x))


def _validate(rows, stage):
    if not rows or stage not in ("dev", "test"):
        raise ValueError("non-empty R83 data required")
    seen, parts = set(), {}
    for s, k, fold, x, y in rows:
        if (type(s) is not int or s <= 0 or not isinstance(k, str) or not k or k in seen
                or parts.setdefault(s, fold) != fold or not isfinite(x)
                or type(y) is not int or y not in (0, 1)):
            raise ValueError("broken school, student, baseline, or outcome")
        seen.add(k)
    if set(parts.values()) != set(source.STAGES[stage]):
        raise ValueError("partition mismatch")


def interval(anchor, cap=BUDGET):
    if not (.005 <= anchor <= .995 and 0 <= cap <= 1):
        raise ValueError("invalid anchor or allowed excess loss")
    if cap == 0:
        return anchor, anchor
    return max(.005, 1-sqrt((1-anchor)**2+cap)), min(.995, sqrt(anchor**2+cap))


def boundary(p, q):
    """Minimax regret and common-interval endpoints. Empty when left > right."""
    a, b = sorted((p, q))
    point = (1+a*a-(1-b)**2)/2
    optimum = max(point*point-a*a, (1-point)**2-(1-b)**2)
    lo, hi = interval(b)[0], interval(a)[1]
    return max(0., optimum), lo, hi


def decide(arm, p, q, weights=()):
    if arm not in ARMS or arm in SIMPLE:
        raise ValueError("not a blending policy")
    if arm in LEARN:
        if len(weights) != 2 or not all(0 <= u <= 1 for u in weights):
            raise ValueError("two calibrated coefficients required")
        w = weights[int(q > p)]
    else:
        w = .5
    proposal = p + w*(q-p)
    if arm in ("half", "learned"):
        return proposal
    if arm == "single":
        return _limit(proposal, *interval(p))
    _, lo, hi = boundary(p, q)
    return _limit(q, *interval(p)) if lo > hi else _limit(proposal, lo, hi)


def _inputs(rows, mu, sd, clock):
    frame = source.visible(rows, "enrolled" if clock == "sham" else clock)
    if clock == "sham":
        census = defaultdict(list)
        for s, _, _, x in rows:
            census[s].append(x)
        keys = sorted(census)
        if len(keys) < 2:
            raise ValueError("foreign roster unavailable")
        other = {s: fmean(census[t]) for s, t in zip(keys, keys[1:]+keys[:1], strict=True)}
        for row, slot in zip(rows, frame, strict=True):
            slot[2] = other[row[0]]
    for x, n, mean in frame:
        z = 0. if x is None else _limit((x-mu)/sd, -4., 4.)
        c = 0. if n == 0 else _limit((mean-mu)/sd, -4., 4.)*n/(n+12)
        yield z, c


def _features(name, z, c):
    if name == "logit":
        return 1., z
    if name == "joint":
        return 1., z, c
    if name == "peer":
        return 1., c
    if name not in ("rich", "spline"):
        raise ValueError("bad basis")
    base = (1., z, max(0., z+1), max(0., z), max(0., z-1))
    return base+(c, z*c) if name == "rich" else base


def _fit(name, signals, y):
    design = np.asarray([_features(name, *v) for v in signals], dtype=float)
    b = np.zeros(design.shape[1])
    penalty = np.eye(len(b))*4
    penalty[0, 0] = 0.
    for _ in range(16):
        p = 1/(1+np.exp(-np.clip(design@b, -25., 25.)))
        h = (design.T*(p*(1-p)))@design+penalty
        b += np.linalg.solve(h, design.T@(y-p)-penalty@b)
    if not np.isfinite(b).all():
        raise ValueError("unidentified model")
    return b.tolist()


def _sig(name, signal, coef):
    eta = fsum(a*b for a, b in zip(_features(name, *signal), coef, strict=True))
    return _limit(1/(1+exp(-_limit(eta, -25., 25.))))


def calibration(pairs):
    bins = ([], [])
    for p, q, y in pairs:
        if p != q:
            bins[int(q > p)].append((q-p, y-p))
    return [_limit(fsum(d*r for d, r in vals)/(.05+fsum(d*d for d, _ in vals)), 0., 1.)
            for vals in bins]


def _pack(arm, train, reserved):
    if arm not in ARMS:
        raise ValueError("unknown head")
    x = [r[3] for r in train]
    y = np.asarray([r[4] for r in train], dtype=float)
    if len(set(y)) != 2:
        raise ValueError("constant training labels")
    if arm == "prior":
        return {"mean": _limit(float(y.mean()))}
    mu, sd = fmean(x), pstdev(x)
    if not sd:
        raise ValueError("constant input")
    timing = ("before" if arm in ("logit", "spline") else
              "peers_only" if arm == "peer" else "enrolled")
    signals = list(_inputs([r[:4] for r in train], mu, sd, timing))
    names = (arm,) if arm in SIMPLE else ("logit", "joint")
    head = dict(center=mu, scale=sd)
    for name in names:
        head[name] = _fit(name, signals, y)
    if arm in LEARN:
        calibration_set = _inputs([r[:4] for r in reserved], mu, sd, "enrolled")
        head["weights"] = calibration(
            (_sig("logit", pair, head["logit"]), _sig("joint", pair, head["joint"]), row[4])
            for pair, row in zip(calibration_set, reserved, strict=True))
    return head


def fit(data, arm=None):
    _validate(data, "dev")
    train, reserved = ([r for r in data if r[2] == split] for split in ("fit", "cal"))
    if arm is None:
        return {name: _pack(name, train, reserved) for name in ARMS}
    return _pack(arm, train, reserved)


def subset(table, arm):
    return table[arm]


def forecast(frame, head, arm):
    """Accept only a predictor projection, never a label array."""
    if arm not in ARMS or not frame or any(len(r) != 4 for r in frame):
        raise ValueError("expected outcome-free input")
    if arm == "prior":
        return [head["mean"]]*len(frame)
    timing = ("before" if arm in ("logit", "spline") else "peers_only" if arm == "peer"
              else "sham" if arm == "sham" else "enrolled")
    signals = _inputs(frame, head["center"], head["scale"], timing)
    if arm in SIMPLE:
        return [_sig(arm, values, head[arm]) for values in signals]
    return [decide(arm, _sig("logit", values, head["logit"]),
                   _sig("joint", values, head["joint"]), head.get("weights", ()))
            for values in signals]


def predict(rows, head, arm):
    return forecast([r[:4] for r in rows], head, arm)


def losses(rows, head, arm):
    _validate(rows, "test")
    return [(a-row[4])**2 for a, row in zip(predict(rows, head, arm), rows, strict=True)]


if __name__ == "__main__":
    from research.round54.cost import worker
    worker(*sys.argv[1:], engine=sys.modules[__name__])
