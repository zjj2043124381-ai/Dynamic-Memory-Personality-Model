"""Direction and duration diagnostics on simulated substitutions only."""
from collections import Counter
from statistics import fmean

from dmpm.guarded_exit import score
from research.round46.correction import COST, flip


def gates(t, f, mu):
    """Return decision flags and price-adjusted values for both orientations."""
    triples = list(zip(t, f, mu, strict=True))
    v = fmean((x-y)*(2*m-x-y) for x, y, m in triples)
    penalty = .02*fmean(abs(x-y) for x, y, _ in triples)
    size = .5*fmean((x-y)**2 for x, y, _ in triples)
    values = {"always": (size, size), "never": (0., 0.), "symmetric": (size, size),
              "direction": (v, -v), "cautious": (v-penalty, -v-penalty)}
    return {k: [(k == "always" or value > COST, value-COST) for value in pair]
            for k, pair in values.items()}


def trial(h, fit, factual):
    # Stop the replay after four scored minutes. The gate sees only the first offers.
    end = 0
    targets = []
    for end, (t, _) in enumerate(h, 1):
        if t:
            targets.append(t)
            if len(targets) == 4:
                break
    prefix = h[:end]
    origin = next(b for _, c in prefix for b, _, _ in c)
    alt, external = [], []
    score(flip(prefix), "guard", fit, trace=alt)
    stripped = []
    for t, c in prefix:
        stripped.append((t, [r for r in c if r[0] != origin]))
        if t:
            break
    score(stripped, "equal", fit, trace=external)
    actions = gates(*[[p[0] for p in tr[0]] for tr in (factual, alt, external)])
    delta = []
    for j, t in enumerate(targets):
        delta.append(fmean((b[0]-y)**2-(a[0]-y)**2
                           for (_, y), a, b in zip(t, factual[j], alt[j], strict=True)))
    return actions, delta, factual[0][0][3] != alt[0][0][3]


def report(records):
    n = len(records)
    out = {}
    for key in records[0][0]:
        count = Counter()
        current, gains, estimates, complete = [], [], [], []
        for actions, delta, _ in records:
            (rt, rv), (ft, fv) = actions[key]
            count["repair"] += rt
            count["corrupt"] += ft
            estimates.append(.75*rt*rv+.25*ft*fv)
            def gain(x):
                return .75*rt*(x-COST)+.25*ft*(-x-COST)
            current.append(gain(delta[0]))
            gains.append(gain(fmean(delta)))
            if len(delta) == 4:
                complete.append(gains[-1])
        out[key] = dict(accept=count, expected=fmean(estimates), current=fmean(current),
                        horizon=fmean(gains), complete=fmean(complete) if complete else None,
                        hurt=sum(x < 0 for x in gains), helped=sum(x > 0 for x in gains),
                        weighted_accept=(.75*count["repair"]+.25*count["corrupt"])/n)
    return dict(n=n, at_risk=[sum(len(d) >= k for _, d, _ in records) for k in range(1, 5)],
                lambda_changes=sum(flag for _, _, flag in records), policies=out)
