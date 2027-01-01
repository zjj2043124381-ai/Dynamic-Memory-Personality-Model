"""Lightweight R48 cell 10: complete-day source coefficient, original gate."""
from .cross_memory import clip
from .guarded_exit import endpoint
from .unordered_strength import _total, coefficient


def predict(history, arm, fit, *, trace=None):
    """Evaluate each target before releasing that day's C feedback.

    The caller may deduplicate repeated target topics. Keep only topic counts
    and, until the first qualifying day ends, counts by source.
    """
    if arm != "guard10":
        raise ValueError("unknown day guard")
    prefix, bins = {}, {}
    w = None
    steps = days = 0
    loss = 0.
    for targets, context in history:
        if targets:
            if w is None:
                raise ValueError("three previous sources required")
            shared = .75*(_total(bins, fit)/(steps+6))
            values = []
            for k, _ in targets:
                base = fit[k]
                i = clip(base)
                hits, n = bins.get(k, (0, 0))
                d = shared+.25*((hits-n*base)/(n+6))
                a = i if steps < 50 and abs(d) <= .05+1e-14 else clip(base+d)
                values.append(endpoint(i, a, w, steps >= 50 or i < .6))
            if trace is not None:
                trace.append(values)
            loss += sum((p-y)**2 for p, (_, y) in zip(values, targets, strict=True))/len(values)
            days += 1
        for src, k, y in context:
            if w is None:
                count = prefix.get(src)
                if count is None:
                    prefix[src] = [y, 1]
                else:
                    count[0] += y
                    count[1] += 1
            stat = bins.get(k)
            if stat is None:
                bins[k] = [y, 1]
            else:
                stat[0] += y
                stat[1] += 1
            steps += 1
        if w is None and len(prefix) >= 3:
            w = coefficient(prefix)
            prefix.clear()
    if not days:
        raise ValueError("missing targets")
    return loss/days
