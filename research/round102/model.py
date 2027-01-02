"""School memory with mutually exclusive sources and an individual debit."""
from collections import defaultdict
from math import exp, fsum, isfinite
from statistics import fmean, pstdev
import sys

import numpy as np

from research.round83.model import calibration, interval

ARMS = ("repair", "logit", "joint", "primary", "secondary", "repeat", "spline",
        "rich", "half", "calibrated", "severity", "lottery", "unlimited")
GATED = ("repair", "severity", "lottery", "unlimited")
DIRECT = ("logit", "joint", "primary", "secondary", "repeat", "spline", "rich")
CAP = .008
PRICE = .00003
UNIT = 10**9


def require(ok):
    if not ok:
        raise ValueError("invalid school memory input")


def _validate(rows, stage):
    require(stage in ("dev", "test") and rows)
    assignments = ({}, {})
    unique = set()
    for s, p, token, group, x, y in rows:
        require(type(s) is int and s > 0 and type(p) is int and p > 0)
        require(isinstance(token, str) and token and token not in unique)
        require(isfinite(x) and type(y) is int and y in (0, 1))
        unique.add(token)
        for index, key in zip(assignments, (s, p), strict=True):
            require(index.setdefault(key, group) == group)
    require(set(assignments[0].values()) == ({"test"} if stage == "test" else {"fit", "cal"}))


def _scaled(x, mu, scale):
    return round(UNIT*min(4., max(-4., (x-mu)/scale)))


def features(frame, mu, scale, use_context=True):
    """Inclusion-exclusion on integer sums. Never transfer scores across splits."""
    banks = defaultdict(lambda: [0, 0])
    scaled = []
    for s, p, code, group, x in frame:
        z = _scaled(x, mu, scale)
        scaled.append(z)
        if use_context:
            for key in ((group, s, None), (group, None, p), (group, s, p)):
                banks[key][0] += z
                banks[key][1] += 1
    result = []
    for (s, p, _, group, _), z in zip(frame, scaled, strict=True):
        if not use_context:
            result.append((z/UNIT, 0., 0., 0., 0., 0., 0))
            continue
        current, n = banks[group, s, None]
        former, m = banks[group, None, p]
        both, j = banks[group, s, p]
        require(1 <= j <= min(n, m))
        result.append((z/UNIT, (former-both)/(UNIT*(m-j+12)),
                       (current-both)/(UNIT*(n-j+12)), (both-z)/(UNIT*(j-1+12)),
                       (former-z)/(UNIT*(m-1+12)), (current-z)/(UNIT*(n-1+12)), j-1))
    return result


def _features(arm, row):
    z, a, b, c, old, new, _ = row
    factors = (1., z)
    if arm == "logit":
        return factors
    if arm == "joint":
        return factors+(a, b, c)
    if arm in ("primary", "secondary", "repeat"):
        return factors+{"primary": (old,), "secondary": (new,), "repeat": (old, new)}[arm]
    require(arm in ("spline", "rich"))
    basis = factors+tuple(max(0., z-k) for k in (-1., 0., 1.))
    return basis if arm == "spline" else basis+(a, b, c, z*a, z*b, z*c)


def _fit(name, signals, y):
    x = np.asarray([_features(name, row) for row in signals], dtype=float)
    beta = np.zeros(x.shape[1])
    reg = np.eye(len(beta))*4
    reg[0, 0] = 0.
    for _ in range(16):
        p = 1/(1+np.exp(-np.clip(x@beta, -25., 25.)))
        beta += np.linalg.solve((x.T*(p*(1-p)))@x+reg, x.T@(y-p)-reg@beta)
    require(np.isfinite(beta).all())
    return beta.tolist()


def _sig(name, row, head):
    value = fsum(x*y for x, y in zip(_features(name, row), head[name], strict=True))
    return min(.995, max(.005, 1/(1+exp(-max(-25., min(25., value))))))


def _train(arm, train, cal):
    require(arm in ARMS)
    x = [r[4] for r in train]
    y = np.asarray([r[5] for r in train], dtype=float)
    mu, sd = fmean(x), pstdev(x)
    require(sd > 0 and len(set(y)) == 2)
    out = dict(arm=arm, mu=mu, sd=sd)
    inputs = features([r[:5] for r in train], mu, sd, arm not in ("logit", "spline"))
    for name in ((arm,) if arm in DIRECT else ("logit", "joint")):
        out[name] = _fit(name, inputs, y)
    if arm in (*GATED, "calibrated"):
        panel = features([r[:5] for r in cal], mu, sd)
        out["mix"] = calibration((_sig("logit", u, out), _sig("joint", u, out), r[-1])
                                 for u, r in zip(panel, cal, strict=True))
    return out


def fit(data, arm=None):
    _validate(data, "dev")
    train, cal = ([r for r in data if r[3] == name] for name in ("fit", "cal"))
    if arm is None:
        return {a: _train(a, train, cal) for a in ARMS}
    return _train(arm, train, cal)


def subset(model, arm):
    require(model[arm]["arm"] == arm)
    return model[arm]


def risks(p, q, action, fee):
    """One excess for each possible binary outcome relative to its better anchor."""
    return (action*action-min(p, q)**2+fee-CAP,
            (1-action)**2-(1-max(p, q))**2+fee-CAP)


def proposal(p, q, alpha):
    require(.005 <= min(p, q) <= max(p, q) <= .995 and 0 <= alpha <= 1)
    pmin, pmax = interval(p, CAP-PRICE)
    qmin, qmax = interval(q, CAP-PRICE)
    lo, hi = max(pmin, qmin), min(pmax, qmax)
    conflict = lo > hi
    change = (min(pmax, max(pmin, q)) if conflict
              else min(hi, max(lo, p+alpha*(q-p))))
    current = max(0., *risks(p, q, p, 0.))
    next_gap = max(0., *risks(p, q, change, PRICE))
    return change, current > 1e-12 and not conflict, current-next_gap, conflict


def select(frame, jobs, arm):
    require(arm in GATED and len(frame) == len(jobs))
    groups = defaultdict(list)
    for i, row in enumerate(frame):
        groups[row[0]].append(i)
    chosen = set()
    for ids in groups.values():
        if arm == "unlimited":
            chosen.update(ids)
            continue

        def priority(i):
            _, fix, smaller, _ = jobs[i]
            return (not fix if arm == "repair" else False,
                    -smaller if arm != "lottery" else 0., frame[i][2])

        chosen.update(sorted(ids, key=priority)[:len(ids)//2])
    return [i in chosen for i in range(len(frame))]


def serve(frame, head, arm):
    require(arm in ARMS and head["arm"] == arm and frame)
    signals = features(frame, head["mu"], head["sd"], arm not in ("logit", "spline"))
    released = [False]*len(frame)
    if arm in DIRECT:
        return [_sig(arm, u, head) for u in signals], released
    pairs = [(_sig("logit", u, head), _sig("joint", u, head)) for u in signals]
    if arm == "half":
        return [(p+q)/2 for p, q in pairs], released
    if arm == "calibrated":
        return [p+(q-p)*head["mix"][int(q > p)] for p, q in pairs], released
    jobs = [proposal(p, q, head["mix"][int(q > p)]) for p, q in pairs]
    released = select(frame, jobs, arm)
    return [jobs[i][0] if released[i] else pair[0] for i, pair in enumerate(pairs)], released


def predict(rows, head, arm):
    return serve([r[:5] for r in rows], head, arm)


def losses(data, head, arm):
    _validate(data, "test")
    pred, used = predict(data, head, arm)
    return [(x-row[5])**2 for x, row in zip(pred, data, strict=True)]


if __name__ == "__main__":
    from research.round54.cost import worker
    worker(*sys.argv[1:], engine=sys.modules[__name__])
