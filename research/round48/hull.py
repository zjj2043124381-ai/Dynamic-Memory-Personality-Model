"""R48 post-hoc feasibility with one probability per account, day and topic.

The oracle knows the target-group label mean, never a deployable feature.
It can mix its experts anew in every group, without paying runtime cost.
It therefore gives a lower bound on loss for every rule in that hull,
not a fitted model, selection criterion or population confidence interval.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.cross_memory import clip
from dmpm.person_risk import cvar95
from dmpm.safe_strength import GATE, MAIN, State, predict
from .bounds import LIMIT, limits
from .cost import LOCK, fit, histories, validate

EXPERTS = ("equal", "q", "window", "adaptive")
CLASSES = ("locked", "both_anchors", "plus_q", "plus_window", "plus_adaptive",
           "plus_q_window", "plus_all", "unrestricted")
# Indices of nested classes. The three single additions need not be nested.
EDGES = ((0, 1), (1, 2), (1, 3), (1, 4), (2, 5), (3, 5), (5, 6), (4, 6), (6, 7))
EPS = 1e-12


def intervals(state, k, model, experts):
    i, a, _, shift = state.components(k, model)
    u = clip(model[k]+shift)
    equal, q, window, adaptive = experts
    def hull(*extra):
        points = (i, u, equal, *extra)
        return min(points), max(points)
    safe = tuple(limits(i, a, u, state.w, y)[0] for y in (0, 1))
    return (safe, hull(), hull(q), hull(window), hull(adaptive),
            hull(q, window), hull(q, window, adaptive), (0., 1.))


def minima(n, positive, lo, hi):
    """Total losses of a common group prediction and a per-target relaxation."""
    if not (type(n) is int and type(positive) is int and 0 <= positive <= n
            and n and 0 <= lo <= hi <= 1):
        raise ValueError("invalid group or interval")
    p = min(hi, max(lo, positive/n))
    tied = (n-positive)*p*p + positive*(1-p)**2
    loose = (n-positive)*lo*lo + positive*(1-hi)**2
    if tied+EPS*n < loose:
        raise ArithmeticError("group floor below individual floor")
    return tied, loose


def _groups(targets, columns):
    groups = {}
    for (k, y), *forecasts in zip(targets, *columns, strict=True):
        values = tuple(row[0] for row in forecasts)
        group = groups.setdefault(k, [0, 0, values])
        if y not in (0, 1) or group[2] != values:
            raise ValueError("invalid label or inconsistent same-topic forecast")
        group[0] += 1
        group[1] += y
    return groups


def account(history, model, traces, counts):
    """Weight each group by its target count within the day, then average days."""
    state, days = State(), 0
    size = len(CLASSES)
    tied, loose = [0.]*size, [0.]*size
    for targets, context in history:
        if targets:
            groups = _groups(targets, [traces[key][days] for key in EXPERTS])
            for k, (n, successes, values) in groups.items():
                counts["groups"] += 1
                counts["targets"] += n
                counts["repeated_groups"] += n > 1
                counts["mixed_groups"] += 0 < successes < n
                bounds = intervals(state, k, model, values)
                for inner, outer in EDGES:
                    if (bounds[inner][0] < bounds[outer][0]-EPS or
                            bounds[inner][1] > bounds[outer][1]+EPS):
                        raise ArithmeticError("inconsistent nesting")
                for j, (lo, hi) in enumerate(bounds):
                    x, y = minima(n, successes, lo, hi)
                    tied[j] += x/len(targets)
                    loose[j] += y/len(targets)
            days += 1
        state.update(context, model)
    if not days or any(len(traces[key]) != days for key in EXPERTS):
        raise ValueError("unmatched target days")
    counts["days"] += days
    return [x/days for x in tied], [y/days for y in loose]


def summarize(tied, loose, scores):
    """Pair account losses before taking the upper tail, including signed gains."""
    for values in (tied, loose):
        if any(np.any(values[b] > values[a]+EPS) for a, b in EDGES):
            raise ArithmeticError("loss increased under relaxation")
    if np.any(tied+EPS < loose):
        raise ArithmeticError("per-target floor mismatch")
    out = {}
    for name, grouped, separate in zip(CLASSES, tied, loose, strict=True):
        tails = {a: float(cvar95(grouped-scores[a])) for a in GATE}
        relaxed = {a: float(cvar95(separate-scores[a])) for a in GATE}
        if any(tails[a]+EPS < relaxed[a] for a in GATE):
            raise ArithmeticError("tail decreased under restriction")
        out[name] = dict(mean_floor=float(grouped.mean()),
                         per_target_mean_floor=float(separate.mean()),
                         paired_cvar95_floor=tails, per_target_cvar95_floor=relaxed,
                         incompatible=[a for a in GATE if tails[a] > LIMIT+EPS])
    return out


def proof(root, budget, original):
    meta = validate(root)
    if budget["manifest"] != meta or budget["protocol"] != LOCK:
        raise ValueError("wrong frozen support")
    model = fit(root)
    scores = {k: [] for k in (MAIN, *GATE)}
    grouped, relaxed, counts = [], [], Counter()
    for h in histories(root):
        traces = {key: [] for key in EXPERTS}
        for key in scores:
            scores[key].append(predict(h, key, model, trace=traces.get(key)))
        tied, loose = account(h, model, traces, counts)
        grouped.append(tied)
        relaxed.append(loose)
    if (len(grouped) != original["support"] or original["limit"] != LIMIT
            or any(digest(encode(col)) != budget["scores"][a] for a, col in scores.items())):
        raise ValueError("control or support mismatch")
    x, b = np.asarray(grouped).T, np.asarray(relaxed).T
    for j, arm in ((0, MAIN), (0, "person48"), (1, "equal"), (2, "q"),
                   (3, "window"), (4, "adaptive")):
        if np.any(x[j] > np.asarray(scores[arm])+EPS):
            raise ArithmeticError("oracle worse than a member of its hull")
    output = summarize(x, b, scores)
    for key in ("locked", "both_anchors"):
        old, new = original["hindsight"][key], output[key]
        if (abs(new["per_target_mean_floor"]-old["mean_floor"]) > EPS or
                any(abs(new["per_target_cvar95_floor"][a]-old["paired_cvar95_floor"][a])
                    > EPS for a in GATE)):
            raise ValueError("previous per-target certificate changed")
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, tuning=False,
                hindsight_only=True, lock=LOCK, limit=LIMIT, support=len(grouped),
                counts=counts, hindsight=output)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).parent
    packet = proof(args.root, json.loads((here/"budget.json").read_bytes()),
                   json.loads((here/"bounds.json").read_bytes()))
    data = encode(packet)+b"\n"
    target = here/"hull.json"
    if args.replay:
        if target.read_bytes() != data:
            raise ValueError("hull replay mismatch")
    else:
        with target.open("xb") as f:
            f.write(data)
    print(digest(data))
