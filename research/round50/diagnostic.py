"""R50 paired probability-shift diagnostics. Aggregate outputs only.

All unqualified gains, excesses, displacement and cost use the full panel.
The warning analysis uses effective proposals only. A warning is an abstention,
not an observed adverse educational outcome. eta estimates P(Y=1).
"""
from math import fsum, isfinite
from statistics import fmean


EPS, TOL, LARGE, PRICE = 1e-14, 1e-12, .008, .000025


def _tail(v):
    order = sorted(v, reverse=True)
    k, j = divmod(len(v), 20)
    return (20*fsum(order[:k])+j*order[k])/len(v)


def _large(d):
    return d >= LARGE-EPS


def _warnings(rows, total):
    """Conditional calibration and large-harm mass per original person."""
    if not rows:
        return dict(n=0, count=0, rate=None, predicted=None, brier=None,
                    harm=0., expected_harm=0., expected_positive_part=0.)
    d, prob, burden, positive = zip(*rows)
    flags = [_large(x) for x in d]
    return dict(n=len(rows), count=sum(flags), rate=fmean(flags), predicted=fmean(prob),
                brier=fmean((p-y)**2 for p, y in zip(prob, flags)),
                harm=fsum(x for x in d if _large(x))/total, expected_harm=fsum(burden)/total,
                expected_positive_part=fsum(positive)/total)


def _lift(active, withheld):
    """Same warning count, uniform individual allocation. No pair claim.

    Also rank model risk with fractional ties at the boundary. Neither the
    budget nor the ranking uses the number of observed large harms.
    """
    rows = active + withheld
    k, n = len(withheld), len(rows)
    hits = sum(_large(r[0]) for r in withheld)
    expected = k*sum(_large(r[0]) for r in rows)/n if n else 0.
    out = dict(flags=k, hits=hits, uniform_hits=expected, lift=None,
               ranked_hits=None, ranked_lift=None)
    if not 0 < k < n:
        return out
    cutoff = sorted((r[1] for r in rows), reverse=True)[k-1]
    ahead = [d for d, p, *_ in rows if p > cutoff]
    ties = [d for d, p, *_ in rows if p == cutoff]
    ranked = sum(map(_large, ahead)) + (k-len(ahead))*fmean(map(_large, ties))
    out["ranked_hits"] = ranked
    if expected:
        out.update(lift=hits/expected, ranked_lift=ranked/expected)
    return out


def summarize(base, plus, minus, chosen, eta, outcomes):
    """One aligned probability per person and arm. plus may point either way."""
    n = len(base)
    if not n:
        raise ValueError("empty panel")
    losses = {k: [] for k in ("base", "plus", "minus", "coin", "chosen", "chosen_reverse")}
    active, withheld, shifts, applied = [], [], [], []
    for b, p, m, s, e, y in zip(base, plus, minus, chosen, eta, outcomes, strict=True):
        if (y not in (0, 1) or any(not isfinite(v) or not 0 <= v <= 1 for v in (b, p, m, s, e))
                or abs((p-b)+(m-b)) > TOL or min(abs(s-p), abs(s-b)) > TOL):
            raise ValueError("invalid probability, outcome, opposite shift or action")
        # Keep public aggregate counts JSON-native even for scalar array inputs.
        b, p, m, s, e, y = map(float, (b, p, m, s, e, y))
        d = p-b
        take = abs(s-p) < abs(s-b) and abs(d) > EPS
        lb, lp, lm = (b-y)**2, (p-y)**2, (m-y)**2
        coin = (lp+lm)/2
        if abs(coin-lb-d*d) > TOL or abs((lp-lm)/2 - 2*d*(b-y)) > TOL:
            raise ValueError("opposite-shift loss identity failed")
        for dest, val in zip(losses.values(), (lb, lp, lm, coin, (s-y)**2, lm if take else lb)):
            dest.append(val)
        shifts.append(d)
        applied.append(s-b)
        if abs(d) <= EPS:
            continue
        # Risk is computed for the offered correction even if it was refused.
        d0, d1 = p*p-b*b, (1-p)**2-(1-b)**2
        prob = (1-e)*_large(d0) + e*_large(d1)
        burden = (1-e)*d0*_large(d0) + e*d1*_large(d1)
        positive = (1-e)*max(0., d0) + e*max(0., d1)
        (active if take else withheld).append((lp-lb, prob, burden, positive))

    arms = {}
    for name, series in losses.items():
        gap = [v-b for v, b in zip(series, losses["base"])]
        arms[name] = dict(mean=fmean(series), excess=fmean(gap), worse=sum(x > EPS for x in gap),
                          worst=max(series), worst_excess=max(gap), paired_tail=_tail(gap))
    gain, harm, missed, avoided = (fsum(max(0., sign*r[0]) for r in rows)/n
                                  for rows in (active, withheld) for sign in (-1, 1))
    if (abs(arms["chosen"]["excess"]-(harm-gain)) > 3*TOL
            or abs(arms["plus"]["excess"]-(harm-gain+avoided-missed)) > 3*TOL):
        raise ValueError("gain / harm mismatch")
    offers = len(active)+len(withheld)
    return dict(n=n, opportunities=offers, active=len(active), abstained=len(withheld),
                coverage=len(active)/n, uptake=len(active)/offers if offers else None,
                l1=fmean(map(abs, shifts)), squared=fmean(v*v for v in shifts),
                chosen_l1=fmean(map(abs, applied)), chosen_squared=fmean(v*v for v in applied),
                arms=arms, gain=gain, harm=harm, missed=missed, avoided=avoided,
                net=gain-harm-PRICE*len(active)/n, warning=_lift(active, withheld),
                rare={k: _warnings(rows, n) for k, rows in (
                    ("offers", active+withheld), ("active", active), ("abstained", withheld))})
