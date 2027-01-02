"""R65 exploratory hand-checks. Fixtures have different losses and units.

All inputs are invented. No fitting, external rows, wall-clock benchmarks,
causal claims, performance comparisons on people, or proof of physical erasure.
"""

from fractions import Fraction as F
from math import comb, prod, sqrt


def drift():
    """AX, AY, BX observed, BY unknown. Independent binomial cells of size 10."""
    observed = (4, 6, 6)
    x, y, z = rates = tuple(F(k, 10) for k in observed)
    q = y + z - x
    odds = (y / (1 - y)) * (z / (1 - z)) / (x / (1 - x))

    def probability(params):
        return float(prod(comb(10, k) * p**k * (1 - p)**(10 - k)
                          for k, p in zip(observed, params, strict=True)))

    # The unrestricted interaction allows all BY rates in [0, 1] at fixed
    # observed law. Equal realized counts under two additive laws are weaker.
    variance = sum(p * (1 - p) / 10 for p in rates)
    return dict(probability_additive=float(q), logit_additive=float(odds / (1 + odds)),
                unrestricted_by=[0, 1], plug_in_variance=float(variance),
                plug_in_se=sqrt(variance),
                expected_brier_at_q=[float(p * (1 - q)**2 + (1 - p) * q**2)
                                     for p in (q, 1 - q)],
                count_probability=[probability(rates), probability([1 - p for p in rates])])


def cold_start():
    """One forecast on day 3 per person. The unseen block on day 4 is excluded.

    Pairs are (previous label, release day). Every arm pays .01 per forecast.
    Leak purposely uses unavailable labels. The revised world is a sensitivity.
    """
    prior = ((1, 1), (0, 1), (1, 4), (0, 4))
    available = [day <= 3 for _, day in prior]
    leak = [F(1 + 2 * y, 4) for y, _ in prior]
    neutral = [F(1, 2)] * 4
    legal = [p if ok else F(1, 2) for p, ok in zip(leak, available)]

    def score(p, target):
        paid = [(a - y)**2 + F(1, 100) for a, y in zip(p, target, strict=True)]
        return dict(mean=float(sum(paid) / len(paid)), worst=float(max(paid)),
                    paid=list(map(float, paid)))

    labels = dict(minus=[1, 0, 0, 1], plus_initial=[1, 0, 1, 0], plus_revised=[0, 1, 1, 0])
    return dict(available=available, labels=labels, worlds={
        name: dict(legal=score(legal, y), neutral=score(neutral, y), leak=score(leak, y))
        for name, y in labels.items()})


def retrieval():
    """One seat per key after resolving K1 to v2 and deduplicating K3.

    K4 revoked, K8 conflicting, K5/K6 neighbors of uncertain authority.
    Every adoption pays .01. Free abstention has Brier .25, zero relative gain.
    """
    labels = (1, 0, 1, 0, 1, 0, 0, 1)
    forecasts = (1, 0, 1, 1, 0, 0, 1, 0)
    arms = dict(strict={1, 2, 3, 7}, context={1, 2, 3, 5, 6, 7}, wide=set(range(1, 9)))
    out = {}
    for name, keys in arms.items():
        errors = [(F(1 + 3 * forecasts[k-1], 5) - labels[k-1])**2 for k in keys]
        net = len(keys) * F(24, 100) - sum(errors)
        out[name] = dict(adopted=len(keys), correct=sum(e < F(1, 4) for e in errors),
                         brier=float(sum(errors) / len(keys)), coverage=len(keys) / len(labels),
                         misuse_if_neighbors_allowed=len(keys & {4, 8}),
                         misuse_if_neighbors_forbidden=len(keys & {4, 5, 6, 8}),
                         net=float(net), net_per_query=float(net / len(labels)))
    return out


def check_value(cost=.03, accept_correct=.9, accept_wrong=.2):
    """K5 is wrong, K6 right. Charge both checks, adoption only on passing.

    Conditional pass rates determine the mean. Cross-check independence is
    unnecessary for the mean and would matter for joint errors and tail risk.
    """
    c, t, f = (F(str(x)) for x in (cost, accept_correct, accept_wrong))
    if c < 0 or not (0 <= t <= 1 and 0 <= f <= 1):
        raise ValueError("need a nonnegative cost and two pass probabilities")
    right = F(1, 4) - F(1, 25) - F(1, 100)
    wrong = F(1, 4) - F(16, 25) - F(1, 100)
    gross = t * right + f * wrong
    return dict(net=float(gross - 2*c), tie_vs_reject=float(gross/2),
                tie_vs_unchecked=float((gross - right - wrong)/2))


def withdrawal():
    """Write parent and sources, then summaries, then cache. Revoke parent.

    Only post-revocation readable derivatives count as residue. Earlier reads
    cannot be undone. Missing outputs cost their absolute replay targets.
    """
    def build(parent):
        a, b = (parent + 4)/2, (parent + 6)/2
        return [a, b, (a + b)/2]

    old, target = build(10), build(0)
    scenarios = dict(parent_only=old, closure=[None]*3, replay=target,
                     missing_first=[None, *old[1:]], hidden_copy=[None]*3 + [old[-1]])
    result = {}
    for name, values in scenarios.items():
        goal = target + ([target[-1]] if name == "hidden_copy" else [])
        live = [(v, g) for v, g in zip(values, goal, strict=True) if v is not None]
        loss = sum(abs(v - g) for v, g in live)
        result[name] = dict(outputs=len(values), residual=sum(v != g for v, g in live),
                            readable_loss=loss, loss=loss + sum(abs(g) for v, g in
                                                                 zip(values, goal) if v is None))
    return dict(old=old, target=target, scenarios=result)


# Build, resident GiB, query/update/revoke/invalidation rates in micro-units,
# invalidations, peak GiB and p95 milliseconds. The last two are hard gates.
SYSTEMS = {
    "A": (120, ".4", ".004", ".010", ".020", ".010", 2000, ".5", 12),
    "B": (200, ".9", ".002", ".012", ".030", ".015", 10000, "1.1", 6),
}


def lifecycle():
    """30-day invoice. Keep invalidations fixed when solving for break-even."""
    def bill(name, q, price):
        build, size, read, write, revoke, flush, count, _, _ = map(F, SYSTEMS[name])
        return (build + 720 * size * price + q * read + 20000 * write
                + 5000 * revoke + count * flush)

    def diff(q, price):
        return bill("B", q, price) - bill("A", q, price)

    price = F(1, 5)
    queries = 1000000
    out = {}
    for name, spec in SYSTEMS.items():
        peak, p95 = spec[-2:]
        out[name] = dict(total=float(bill(name, queries, price)),
                         low_demand=float(bill(name, 100000, price)),
                         memory_ok=F(peak) <= 1, delay_ok=p95 <= 8)
    out["tie_queries"] = float(diff(0, price)/(diff(0, price) - diff(1, price)))
    out["tie_price"] = float(diff(queries, 0)/(diff(queries, 0) - diff(queries, 1)))
    return out


def report():
    return dict(status="PARTIAL", release="BLOCKED", synthetic=True, exploratory=True,
                drift=drift(), cold_start=cold_start(), retrieval=retrieval(),
                checks=check_value(), echo=check_value(accept_correct=1, accept_wrong=1),
                withdrawal=withdrawal(), lifecycle=lifecycle())
