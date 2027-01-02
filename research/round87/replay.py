"""Independent forecast check. No fitting, production inputs or gate helpers.

Start with raw projected histories, cross-fitted coefficients and a logit
lookup from R78. Only aggregate errors leave this module.
"""
from collections import Counter
from math import fsum, tanh

from research.round75.replay import _features
from research.round78.replay import _stats, _triplet


def _clip(x):
    return min(.99, max(.01, x))


def _dot(x, w):
    return fsum(i*j for i, j in zip(x, w, strict=True))


def _take(b, shift, utility, balance):
    if abs(shift) <= 1.e-10 or utility <= .00003:
        return b, balance
    p = b+(.002 if shift > 0 else -.002)
    price = .00003+max((p-y)**2-(b-y)**2 for y in range(2))
    return (p, balance-price) if price <= balance else (b, balance)


def trace(history, keys, heads, policy):
    h = [(tuple(k), y) for k, y in history]
    base = heads["same"]["base"]
    observed = set(tuple(k) for k, _ in heads["known"]["offsets"])
    cells = [_stats(h, base["moments"], s) for s in range(2)]
    primary, secondary = .008, .008
    lr = heads["logit"]["fine"]
    priors = dict(zip(map(tuple, lr["keys"]), lr["prior"], strict=True))
    prior = {k: priors.get(k, .5) for k, _ in h}
    offsets = dict(zip(map(tuple, lr["keys"]), lr["offset"], strict=True))
    memo = {}
    for event in keys:
        key = tuple(event)
        s = key[0]
        if key not in memo:
            q, _, t, _ = _triplet(base, s, cells[s], cells[1-s])
            eta = offsets.get(key, 0.)+_dot(_features(h, prior, key), lr["beta"])
            p = _clip((1+tanh(eta*.5))*.5)
            n = Counter(k for k, _ in h)[key]
            delta = fsum(y-q for k, y in h if k == key)
            own, other = cells[s][0], cells[1-s][0]
            x = [1., s, q-.5, (q-.5)*s, own/(own+4), (q-.5)**2, n/(n+4),
                 delta/(n+4), float(key in observed)]
            x.extend(float(tuple(a) == key) for a in policy["keys"])
            b = _clip(q+_dot(x, policy["own"]))
            x += [t-q, p-q, other/(4+other), (t-q)*s, (p-q)*s]
            c = _clip(q+_dot(x, policy["direct"]))
            d = max(-.15, min(.15, _clip(b+t-q)-b))
            sign = 1 if d > 0 else -1 if d < 0 else 0
            active = abs(d) > 1.e-10
            z = x+[b-.5, d, abs(d)]
            z += [sign*e for e in z]
            win, loss, err = [max(0., _dot(z, coeff)) for coeff in zip(*policy["value"])]
            edge = win-loss+abs(d) if active else 0.
            u = .002*edge-.002**2
            size = min(abs(d), max(0., edge/2))
            shift = sign*size if size*(edge-size) > .00003 else 0.
            fixed = sign*.002 if active else 0.
            out = dict(same=q, half=.5*(t+q), full=t, logit=p,
                       bias=_clip(q+policy["bias"]), calibrate=_clip(q+_dot(x[:4], policy["calibrate"])),
                       own=b, direct=c, always=b+fixed, error=b+fixed*(err < .5),
                       net=b+fixed*(u > .00003), joint=b+shift,
                       unprotected=b+fixed*((b-c)**2-(b+fixed-c)**2 > .00003))
            memo[key] = out, d, u
        out, d, u = memo[key]
        protected, primary = _take(out["own"], d, u, primary)
        alt = out["joint"]-out["direct"]
        hybrid, secondary = _take(out["direct"], alt, .004*abs(alt)-.002**2, secondary)
        yield dict(out, protected=protected, hybrid=hybrid)


def check(panels, heads, policies, predictions, assignments):
    """Secondary check of each forecast and paid score for every arm."""
    count = errors = 0
    gap = 0.
    totals = {a: [] for a in predictions}
    for system, packet in sorted(panels.items()):
        for school, _, _, history, target in packet["rows"]:
            model = policies[assignments[system, school]]
            forecasts = trace(history, (k for k, y in target), heads, model)
            accum = dict.fromkeys(totals, 0.)
            for (_, y), bundle in zip(target, forecasts, strict=True):
                if bundle.keys() != totals.keys():
                    raise ArithmeticError("forecast set mismatch")
                for arm, p in bundle.items():
                    diff = abs(float(predictions[arm][count])-p)
                    gap = max(diff, gap)
                    errors += diff > 1.e-11
                    priced = arm in ("always", "error", "net", "joint", "unprotected", "protected", "hybrid")
                    base = "direct" if arm == "hybrid" else "own"
                    accum[arm] += (p-y)**2 + .00003*(priced and p != bundle[base])
                count += 1
            for arm, amount in accum.items():
                totals[arm].append(amount/len(target))
    if errors or any(len(x) != count for x in predictions.values()):
        raise ArithmeticError(f"R87 forecast replay failed in {errors} cells, max {gap}")
    return dict(arms=len(totals), events=count, comparisons=count*len(totals),
                charged={k: fsum(v)/len(v) for k, v in totals.items()}, max_error=gap)
