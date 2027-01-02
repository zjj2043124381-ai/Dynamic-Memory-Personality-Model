"""Independent Fife predictions with direct enumeration rather than cached sums."""
from math import exp, fsum, isfinite, sqrt


def _envelope(p, q, cost):
    """Inequalities against the better of p and q on each possible label."""
    a, b = sorted((p, q))
    slack = .008-cost
    return max(.005, 1-sqrt((1-b)**2+slack)), min(.995, sqrt(a*a+slack))


def _clip(value, limits):
    return sorted((*limits, value))[1]


def _excess(u, p, q, cost):
    delta = [(u-y)**2-min((p-y)**2, (q-y)**2)+cost-.008 for y in (0, 1)]
    return max(0., *delta)


def _inputs(frame, mu, sd):
    # Use only historical measurements. Identify and skip the focal person by key.
    units = 1_000_000_000
    z = {key: round(units*max(-4., min((x-mu)/sd, 4.))) for _, _, key, _, x in frame}
    if len(z) != len(frame):
        raise ValueError("duplicate identifier")
    for s, p, key, group, _ in frame:
        v = z[key]/units
        feeders, schools, same = [], [], []
        for other, prior, item, partition, _ in frame:
            if partition != group or key == item:
                continue
            if other == s and prior == p:
                same.append(z[item])
            elif other == s:
                schools.append(z[item])
            elif prior == p:
                feeders.append(z[item])

        def avg(pool):
            return sum(pool)/(units*(12+len(pool)))

        a, b, c = [avg(pool) for pool in (feeders, schools, same)]
        old, new = avg(feeders+same), avg(schools+same)
        simple = [1., v]
        knots = simple+[max(0., v+1), max(0., v), max(0., v-1)]
        yield (dict(logit=simple, joint=simple+[a, b, c], primary=simple+[old],
                    secondary=simple+[new], repeat=simple+[old, new], spline=knots,
                    rich=knots+[a, b, c, a*v, b*v, c*v]), len(same))


def _line(beta, x):
    t = fsum(u*v for u, v in zip(beta, x, strict=True))
    return _clip(1/(1+exp(-_clip(t, (-25., 25.)))), (.005, .995))


def _project(p, q, weight):
    proposal = p+(q-p)*weight
    lim = _envelope(p, q, .00003)
    possible = lim[0] <= lim[1]
    safe = _clip(proposal, lim) if possible else _clip(q, _envelope(p, p, .00003))
    initial = _excess(p, p, q, 0.)
    reduce = initial-_excess(safe, p, q, .00003)
    return proposal, safe, possible and initial > 1e-12, reduce


def reconstruct(frame, heads):
    """Compute within-school ranks by counting competitors, not by sorting."""
    params = heads["logit"]
    jobs, views = [], []
    for factors, count in _inputs(frame, params["mu"], params["sd"]):
        direct = {name: _line(heads[name][name], x) for name, x in factors.items()}
        p, q = direct["logit"], direct["joint"]
        w = heads["calibrated"]["mix"][int(q > p)]
        proposal, adjusted, fix, reduction = _project(p, q, w)
        direct.update(half=.5*p+.5*q, calibrated=proposal, unlimited=adjusted)
        jobs.append((not fix, -reduction))
        views.append((direct, count))
    for i, (scores, count) in enumerate(views):
        ids = [j for j, row in enumerate(frame) if row[0] == frame[i][0]]
        debits = {k: k == "unlimited" for k in scores}
        for name, offset in (("repair", 0), ("severity", 1), ("lottery", 2)):
            def key(j):
                return jobs[j][offset:]+(frame[j][2],)
            rank = sum(key(j) < key(i) for j in ids)
            debits[name] = rank < len(ids)//2
            scores[name] = scores["unlimited" if debits[name] else "logit"]
        yield scores, debits, count


def compare(frame, heads, predicted, intersections):
    if not frame or set(heads) != set(predicted) or len(frame) != len(intersections):
        raise ValueError("partial replay")
    error, checks = 0., 0
    for i, (scores, flags, common) in enumerate(reconstruct(frame, heads)):
        if set(scores) != set(predicted) or common != intersections[i]:
            raise ValueError("source assignment or arm mismatch")
        for name, score in scores.items():
            values, choices = predicted[name]
            if len(values) != len(frame) or len(choices) != len(frame) or flags[name] != choices[i]:
                raise ValueError("roster or fee mismatch")
            gap = abs(score-values[i])
            if not isfinite(gap) or gap > 1e-11:
                raise ValueError("independent prediction mismatch")
            error, checks = max(error, gap), checks+1
    return dict(comparisons=checks, max_difference=error, intersections=len(frame))
