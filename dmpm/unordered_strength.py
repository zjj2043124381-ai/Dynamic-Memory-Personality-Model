"""R48 exploratory policy using unordered daily batches, no time-slot ranks.

The first complete prefix with three sources sets a lifetime coefficient.
Daily predictions precede all same-day updates. Input is the validated R48
packet (integer source/topic keys and binary feedback).
"""
from math import comb, fsum

from .cross_memory import clip
from .guarded_exit import endpoint

ARMS = ("unordered", "unordered_fixed", "unordered_static")


def coefficient(prefix):
    """Mean probability of three successes under a uniform source triple.

    Accumulate elementary symmetric sums once, in deterministic key order.
    Choosing a response within each selected source is uniform.
    """
    n = len(prefix)
    if n < 3:
        raise ValueError("three released sources required")
    one = two = three = 0.
    for key in sorted(prefix):
        correct, count = prefix[key]
        r = correct/count
        three += two*r
        two += one*r
        one += r
    h = min(1., max(0., three/comb(n, 3)))
    return .85-.13*h


def _total(bins, fit):
    return fsum(bins[k][0]-bins[k][1]*fit[k] for k in sorted(bins))


def predict(history, arm, fit, *, trace=None, audit=None):
    """Return mean of eligible daily losses. Diagnostic hooks never feed back."""
    if arm not in ARMS:
        raise ValueError("unknown unordered policy")
    linear = arm == "unordered_fixed"
    static = arm == "unordered_static"
    prefix, local = {}, {}
    n = days = 0
    last = loss = 0.
    w = None
    for targets, context in history:
        if targets:
            if w is None:
                raise ValueError("missing warm-up")
            shared = .75*(_total(local, fit)/(n+6))
            cache = {}
            values = []
            for k, _ in targets:
                if k not in cache:
                    prior = fit[k]
                    i = clip(prior)
                    total, count = local.get(k, (0, 0))
                    d = shared+.25*((total-count*prior)/(count+6))
                    a = i if n < 50 and abs(d) <= .05+1e-14 else clip(prior+d)
                    gap = a-i
                    strong = gap*(last-w*gap) > 0
                    p = i+w*gap if linear else endpoint(i, a, w, strong)
                    cache[k] = p
                    if audit is not None:
                        audit(i, a, w, p, strong)
                values.append(cache[k])
            if trace is not None:
                trace.append(values)
            loss += sum((p-y)**2 for p, (_, y) in zip(values, targets, strict=True))/len(targets)
            days += 1
        if not context:
            continue
        daily = {}
        for src, k, y in context:
            if w is None:
                s = prefix.get(src)
                if s is None:
                    prefix[src] = [y, 1]
                else:
                    s[0] += y
                    s[1] += 1
            cell = daily.get(k)
            if cell is None:
                daily[k] = [y, 1]
            else:
                cell[0] += y
                cell[1] += 1
        if w is None and len(prefix) >= 3:
            w = .85 if static else coefficient(prefix)
            prefix.clear()
        last = _total(daily, fit)/len(context)
        n += len(context)
        for k, pair in daily.items():
            if k not in local:
                local[k] = pair
            else:
                local[k][0] += pair[0]
                local[k][1] += pair[1]
    if not days:
        raise ValueError("missing targets")
    return loss/days
