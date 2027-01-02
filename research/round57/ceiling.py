"""Post-hoc W-radius falsification. A hindsight bound, never a predictor."""
from math import fsum
from statistics import fmean

from dmpm import forward_memory as m


def oracle(w, y, radius):
    """Free minimum squared error anywhere in [W-radius,W+radius] intersect [0,1]."""
    if not 0 <= w <= 1 or y not in (0, 1) or not 0 <= radius <= 1:
        raise ValueError("invalid forecast, outcome or radius")
    return max(0., abs(w-y)-radius)**2


def _bracket(gap):
    """Bracket the first nonpositive gap on a grid of one part per million."""
    lo, hi = 0, 1_000_000
    if gap(0.) <= 0:
        return {"already_reachable": True, "upper": 0., "gap_upper": gap(0.)}
    while hi-lo > 1:
        mid = (lo+hi)//2
        if gap(mid/1e6) > 0:
            lo = mid
        else:
            hi = mid
    low, high = lo/1e6, hi/1e6
    a, b = gap(low), gap(high)
    if not a > 0 >= b:
        raise ValueError("invalid radius bracket")
    return dict(already_reachable=False, lower=low, upper=high, gap_lower=a, gap_upper=b)


def _panel(data):
    """All summaries weight a person once, irrespective of retained duration."""
    if not data or any(not series for series in data):
        raise ValueError("empty panel or history")
    target = [fmean(ref for r, ref in seq) for seq in data]

    def scores(radius):
        return [fmean(max(0., r-radius)**2 for r, _ in seq) for seq in data]

    def differences(radius):
        return [x-y for x, y in zip(scores(radius), target, strict=True)]

    baseline = fmean(scores(0.))
    optimal = scores(m.STEP)
    gaps = differences(m.STEP)
    bad = sum(g > m.EPS for g in gaps)
    good = sum(g < -m.EPS for g in gaps)
    n, rest = divmod(len(gaps), 20)
    ordered = sorted(gaps, reverse=True)
    tail = (20*fsum(ordered[:n])+rest*ordered[n])/len(gaps)
    return dict(people=len(data), forecasts=sum(map(len, data)),
                window=baseline, logit=fmean(target), oracle=fmean(optimal),
                possible_mean_gain=baseline-fmean(optimal), oracle_minus_logit=fmean(gaps),
                unreachable=bad, below_reference=good, ties=len(gaps)-bad-good,
                worst_pair=max(gaps), paired_cvar05=tail,
                radius_mean=_bracket(lambda d: fmean(differences(d))),
                radius_every_person=_bracket(lambda d: max(differences(d))))


def report(rows, model):
    """Relax starts, signs, charges and budgets. Even the future answer is known.

    A nonpositive gap only means that a clairvoyant optimizer could match the
    reference. This neither identifies an attainable policy nor changes R57.
    """
    pairs = []
    for _, seq in rows:
        series = []
        for event in m.run(seq, model, "logit", trace=True):
            if event.y not in (0, 1) or not 0 <= event.w <= 1 or not 0 <= event.p <= 1:
                raise ValueError("invalid prediction")
            series.append((abs(event.w-event.y), (event.p-event.y)**2))
        pairs.append(series)
    return dict(status="PARTIAL", release="BLOCKED",
                scope="Post hoc, free hindsight versus logit. Thresholds are necessary only.",
                radius=m.STEP, unit="probability radius, Brier loss, equal people",
                all=_panel(pairs), short=_panel([seq[:8] for seq in pairs]))
