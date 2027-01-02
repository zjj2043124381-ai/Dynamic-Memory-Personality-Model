"""Second calculation by direct peer enumeration and scalar endpoint algebra."""
from math import exp, fsum, isfinite, sqrt


def _clip(x, a, b):
    return max(a, min(b, x))


def _line(h, key, vals):
    t = sum(x*y for x, y in zip(h[key], vals, strict=True))
    return _clip(1/(1+exp(-_clip(t, -25., 25.))), .005, .995)


def _simple(table, x, avg, count):
    h = table["dual"]
    z = _clip((x-h["center"])/h["scale"], -4., 4.)
    c = _clip((avg-h["center"])/h["scale"], -4., 4.) * (count/(count+12))
    knots = [1., z]+[v if v > 0 else 0. for v in (z+1, z, z-1)]
    return dict(logit=_line(table["logit"], "logit", [1., z]),
                joint=_line(table["joint"], "joint", [1., z, c]),
                prior=table["prior"]["mean"],
                peer=_line(table["peer"], "peer", [1., c]),
                spline=_line(table["spline"], "spline", knots),
                rich=_line(table["rich"], "rich", knots+[c, z*c]))


def _blend(p, q, weights):
    # Derive from the minimum allowable performance over the two outcomes.
    left = 1-sqrt(min((1-p)**2, (1-q)**2)+.008)
    right = sqrt(min(p*p, q*q)+.008)
    fallback = _clip(q, 1-sqrt((1-p)**2+.008), sqrt(p*p+.008))
    learned = (1-weights[int(q>p)])*p+weights[int(q>p)]*q
    half = (p+q)/2
    return dict(learned=learned, half=half,
                single=_clip(learned, 1-sqrt((1-p)**2+.008), sqrt(p*p+.008)),
                dual=_clip(learned,left,right) if left <= right else fallback,
                midpoint=_clip(half,left,right) if left <= right else fallback)


def reconstruct(frame, table):
    slots = {}
    for s, token, _, v in frame:
        slots.setdefault(s, []).append((token,v))
    schools = sorted(slots)
    for s, token, _, v in frame:
        peers = [x for pid,x in slots[s] if pid != token]
        avg = fsum(peers)/len(peers) if peers else 0.
        scores = _simple(table, v, avg, len(peers))
        a, b = scores["logit"], scores["joint"]
        w = table["dual"]["weights"]
        scores.update(_blend(a,b,w))
        next_id = schools[(schools.index(s)+1) % len(schools)]
        foreign = slots[next_id]
        avg = fsum(x for _,x in foreign)/len(foreign)
        c = _simple(table, v, avg, len(peers))["joint"]
        scores["sham"] = _blend(a,c,w)["dual"]
        # Bisection gives the irreducible cap independently of the analytic formula.
        low, high = 0., 1.
        for _ in range(55):
            mid = (low+high)/2
            if sqrt(min(a,b)**2+mid)+sqrt((1-max(a,b))**2+mid) >= 1:
                high = mid
            else:
                low = mid
        yield scores, high


def compare(frame, table, predictions, limits):
    error = 0.
    cases = 0
    if (not frame or len(limits) != len(frame) or set(predictions) != set(table)
            or any(len(v) != len(frame) for v in predictions.values())):
        raise ValueError("missing predictions")
    for i, (values, budget) in enumerate(reconstruct(frame,table)):
        for k,v in values.items():
            gap = abs(predictions[k][i]-v)
            if not isfinite(gap) or gap > 1e-10:
                raise ValueError("forecast mismatch")
            cases += 1
            error = max(error,gap)
        if not abs(budget-limits[i]) <= 1e-10:
            raise ValueError("inconsistent envelope")
    return dict(max_difference=error, comparisons=cases, caps=len(limits))
