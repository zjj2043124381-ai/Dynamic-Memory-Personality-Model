"""How many probes distinguish strong content from strong source memory?

Two *specified* synthetic response laws. Each test allocates a fixed number
of probes to each channel before seeing any response. All decisions can
abstain. Only integer weights enter feasibility comparisons.
"""
from __future__ import annotations

from bisect import bisect_right
from fractions import Fraction
from math import comb
import json


def _weights(n, p):
    """Binomial probabilities with the common denominator 10**n removed."""
    return [comb(n, k) * p**k * (10 - p)**(n - k) for k in range(n + 1)]


def _joint(nx, ny):
    """Yield content hits, source hits, mass under A, mass under B."""
    a_x, a_y = _weights(nx, 9), _weights(ny, 7)
    b_x, b_y = _weights(nx, 7), _weights(ny, 9)
    for x in range(nx + 1):
        for y in range(ny + 1):
            yield x, y, a_x[x] * a_y[y], b_x[x] * b_y[y]


def _layers(nx, ny):
    # For a fixed allocation the likelihood ratio increases with x - y.
    values = [[0, 0] for _ in range(nx + ny + 1)]
    for x, y, a, b in _joint(nx, ny):
        values[x - y + ny][0] += a
        values[x - y + ny][1] += b
    return values


def _upper(layers, target, denominator):
    """Relax one decision region at a time, allowing a fractional boundary."""
    remaining = Fraction(denominator, 20)
    success = 0
    for row in (reversed(layers) if target == 0 else layers):
        gain, cost = row[target], row[1 - target]
        if cost >= remaining:
            return (success + remaining * gain / cost) / denominator
        success += gain
        remaining -= cost
    raise AssertionError("the two laws must each have total mass one")


def _thresholds(layers, denominator):
    """Exact best worst-world success, accepting only whole ordered layers."""
    upper = [(len(layers), 0)]
    a = b = 0
    for index in reversed(range(len(layers))):
        a += layers[index][0]
        b += layers[index][1]
        if 20 * b > denominator:
            break
        upper.append((index, a))
    best = a = b = 0
    for index, (left, right) in enumerate(layers):
        a += left
        b += right
        if 20 * a > denominator:
            break
        for first, success in upper:
            if index < first:
                best = max(best, min(success, b))
    return Fraction(best, denominator)


def _subsets(items, cap):
    costs = [(0, 0)]
    for cost, value in items:
        costs.extend([(c + cost, v + value) for c, v in costs if c + cost <= cap])
    return costs


def _single_upper(n, target):
    """Best one-direction deterministic count subset, ignoring the other region."""
    a, b = _weights(n, 9), _weights(n, 7)
    cap = 10**n // 20
    items = [(cost, gain) for cost, gain in (zip(b, a) if target == 0 else zip(a, b))
             if cost <= cap]
    half = len(items) // 2
    right = sorted(_subsets(items[half:], cap))
    costs, best = [], []
    peak = 0
    for c, v in right:
        peak = max(peak, v)
        costs.append(c)
        best.append(peak)
    value = max(v + best[bisect_right(costs, cap - c) - 1]
                for c, v in _subsets(items[:half], cap))
    return Fraction(value, 10**n)


def decision24(x, y):
    """A symmetric split inside the two tied layers at differences +/-1."""
    if any(type(k) is not int or not 0 <= k <= 12 for k in (x, y)):
        raise ValueError("each channel has twelve probes")
    if x - y >= 2 or (x, y) in ((10, 9), (11, 10)):
        return "A"
    if y - x >= 2 or (y, x) in ((10, 9), (11, 10)):
        return "B"
    return "abstain"


def _score(nx, ny, rule):
    total = 10**(nx + ny)
    cells = {world: dict(correct=0, wrong=0, abstain=0) for world in "AB"}
    for x, y, a, b in _joint(nx, ny):
        answer = rule(x, y)
        for world, mass in (("A", a), ("B", b)):
            label = ("abstain" if answer == "abstain" else
                     "correct" if answer == world else "wrong")
            cells[world][label] += mass
    return {w: {k: Fraction(count, total) for k, count in row.items()}
            for w, row in cells.items()}


def witnesses():
    return {
        "joint24": _score(12, 12, decision24),
        "layers27": _score(4, 23, lambda x, y:
                           "A" if x - y >= -14 else "B" if x - y <= -17 else "abstain"),
        "single29": _score(29, 0, lambda x, y:
                           "A" if x >= 25 else "B" if x <= 22 else "abstain"),
    }


def smaller_budgets():
    """Certificates excluding smaller designs, not a search over adaptive probes.

    A relaxed bound below 4/5 excludes any deterministic pair of disjoint
    regions, even if the two optimal one-sided regions would overlap.
    """
    bound = Fraction(0)
    ordered = {}
    for n in range(27):
        for nx in range(n + 1):
            layers = _layers(nx, n - nx)
            if n <= 23:
                one_side = min(_upper(layers, side, 10**n) for side in (0, 1))
                bound = max(bound, one_side)
            else:
                ordered[n] = max(ordered.get(n, 0), _thresholds(layers, 10**n))
    single = {n: min(_single_upper(n, s) for s in (0, 1)) for n in range(24, 29)}
    return dict(through23=bound, whole_layers=ordered, single_channel=single)


def repeated_items():
    """Same per-probe marginals, with all twelve responses per channel copied.

    In the repeated component there are only two independent Bernoulli draws,
    one per channel. The rule is still the same 24-probe rule.
    """
    row = _score(1, 1, lambda x, y: decision24(12 * x, 12 * y))["A"]
    base = witnesses()["joint24"]["A"]
    correct_ceiling = ((base["correct"] - Fraction(4, 5)) /
                       (base["correct"] - row["correct"]))
    error_ceiling = ((Fraction(1, 20) - base["wrong"]) /
                     (row["wrong"] - base["wrong"]))
    return dict(copied=row, max_copied_share=min(correct_ceiling, error_ceiling),
                error_given_decision=base["wrong"] / (1 - base["abstain"]))


if __name__ == "__main__":
    print(json.dumps(dict(witnesses=witnesses(), smaller=smaller_budgets(),
                          dependence=repeated_items()), indent=2, default=float))
