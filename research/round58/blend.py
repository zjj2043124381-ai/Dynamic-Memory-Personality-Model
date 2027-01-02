"""R58 post hoc: choose two static anchors on 2018 calibration players only."""
from math import fsum
from statistics import fmean

from dmpm import recoverable as m


INPUTS = ("base", "logit", "window")
REFERENCES = INPUTS[1:]
GRID = tuple((a, b, 10-a-b) for a in range(11) for b in range(11-a))


def _cvar(xs):
    # Fractionally include the boundary person at exactly five percent.
    x = sorted(xs, reverse=True)
    k, r = divmod(len(x), 20)
    return (20*fsum(x[:k])+r*x[k])/len(x)


def _features(rows, model):
    """Second moments of forecast residuals for each player, all three arms."""
    cache = {}
    people = []
    for team, seq in rows:
        n = len(seq)-1
        if n <= 0:
            raise ValueError("need a prediction")
        predictions = [m.static(seq, model, a, cache) for a in INPUTS]
        terms = [[], [], [], [], [], []]
        for p, q, r, (_, y) in zip(*predictions, seq[1:], strict=True):
            x, z, w = p-y, q-y, r-y
            for col, v in zip(terms, (x*x, z*z, w*w, 2*x*z, 2*x*w, 2*z*w), strict=True):
                col.append(v)
        people.append((team, n, tuple(map(fmean, terms))))
    if not people:
        raise ValueError("empty panel")
    return people


def _loss(moments, weights):
    # Blend probabilities first, then score. The cross terms are essential.
    a, b, c = weights
    if 10 in weights:
        return moments[weights.index(10)]
    return fsum(u*v for u, v in zip(
        (a*a, b*b, c*c, a*b, a*c, b*c), moments, strict=True))/100


def _profile(people, weights):
    if not people:
        return None
    losses = [_loss(row, weights) for _, _, row in people]
    tail = _cvar(losses)
    paired = {}
    for i, arm in enumerate(REFERENCES, 1):
        baseline = [row[i] for _, _, row in people]
        delta = [x-y for x, y in zip(losses, baseline, strict=True)]
        paired[arm] = dict(mean_gap=fmean(delta), paired_cvar05=_cvar(delta),
                           marginal_cvar05_gap=tail-_cvar(baseline),
                           harmed=sum(d > m.EPS for d in delta),
                           helped=sum(d < -m.EPS for d in delta),
                           tied=sum(abs(d) <= m.EPS for d in delta))
    return dict(people=len(people), teams=len({g for g, _, _ in people}),
                forecasts=sum(n for _, n, _ in people), mean=fmean(losses),
                cvar05=tail, worst=max(losses), references=paired,
                max_paired_cvar05=max(r["paired_cvar05"] for r in paired.values()))


def _panels(rows, weights):
    return dict(all=_profile(rows, weights),
                short=_profile([r for r in rows if r[1] <= 8], weights))


def _choose(cal):
    stats = {weights: _panels(cal, weights) for weights in GRID}

    def score(w):
        a = stats[w]["all"]
        return a["mean"], a["max_paired_cvar05"]

    by_mean = min(GRID, key=lambda w: (*score(w), w))
    by_risk = min(GRID, key=lambda w: (*reversed(score(w)), w))
    counts = {}
    for panel in ("all", "short"):
        values = [v[panel]["max_paired_cvar05"] for v in stats.values() if v[panel]]
        counts[panel] = (dict(minimum=min(values),
                              passing=sum(x <= .01 for x in values)) if values else None)
    counts["both_passing"] = (sum(max(p["max_paired_cvar05"] for p in pair.values()) <= .01
                                  for pair in stats.values()) if counts["short"] else None)
    chosen = {k: dict(weights={arm: v/10 for arm, v in zip(INPUTS, w, strict=True)},
                      calibration=stats[w])
              for k, w in (("mean", by_mean), ("minimax", by_risk))}
    return counts, chosen, {"mean": by_mean, "minimax": by_risk}


def report(rows, model, dev):
    # Both choices are final before the first evaluation row is consumed.
    counts, chosen, weights = _choose(_features(dev["cal"], model))
    test = _features(rows, model)
    for name, w in weights.items():
        chosen[name]["test"] = _panels(test, w)
    return dict(status="PARTIAL", release="BLOCKED", candidates=len(GRID),
                scope="Post hoc on the scored 2024 cohort. Static anchors only. No interventions, fees, process receipts or confidence pass.",
                selection="2018 calibration only. Optimize the full panel by mean Brier or maximum paired CVaR vs logit and window. Break ties by the other objective then base/logit/window weights ascending.",
                metric="Mean within player, then equal players. Gap = blend minus reference. CVaR = largest 5% of person losses or paired gaps with fractional boundary.",
                gate="Point paired CVaR <= .01 vs both references. Short = 2-9 qualifying dates. No claim off this 0.1 grid.",
                calibration_feasibility=counts, selected=chosen)
