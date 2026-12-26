"""Exact small benchmarks for memory-limited information valuation.

Synthetic frequencies, not people. Log odds use base 2 for state labels.
Scoring uses natural logarithms. No outcome is sampled.
"""
from __future__ import annotations

import json
from fractions import Fraction as F
from itertools import combinations
from math import fsum, log, sqrt


# Repeated states in a fixed, deliberately asymmetric development panel.
COUNTS = (9, 16, 22, 33, 38, 17, 9)
PROB = tuple(1 / (1 + F(2) ** -s) for s in range(-3, 4))
WINDOW = F(1, 10), F(9, 10)


def value(p, window=WINDOW):
    """Expected payoff of the better option after seeing a uniform sure amount."""
    lo, hi = window
    if not 0 <= p <= 1 or not 0 <= lo < hi <= 1:
        raise ValueError("invalid probability or uniform window")
    if p >= hi:
        return p
    return (lo + hi) / 2 + max(0, p - lo) ** 2 / (2 * (hi - lo))


def signal_example():
    """Purchase before seeing the card or the sure amount; risk-neutral payoffs."""
    # Prior odds 2:1. A card reports the hidden binary outcome correctly 4/5
    # of the time. A fresh threshold is independent of outcome and report.
    prior, accuracy = F(2, 3), F(4, 5)
    positive = prior * accuracy + (1 - prior) * (1 - accuracy)
    plus = prior * accuracy / positive
    minus = prior * (1 - accuracy) / (1 - positive)
    correct = positive * value(plus) + (1 - positive) * value(minus) - value(prior)
    equal = (value(plus) + value(minus)) / 2 - value(prior)
    return dict(prior=prior, positive=positive, plus=plus, minus=minus,
                value_of_signal=correct, wrong_equal_weight=equal)


def costs(cuts, counts=COUNTS, window=WINDOW):
    """Pool adjacent states. A cut at i places state i in the next cell.

    Within each cell use its conditional mean probability to make the
    best decision for each independent sure amount. Regret is exact for
    rational inputs. Excess log loss is in nats per decision.
    """
    cuts = tuple(cuts)
    if (len(counts) != len(PROB)
            or any(type(n) is not int or n < 1 for n in counts)):
        raise ValueError("need seven positive integer frequencies")
    if (any(type(i) is not int or not 0 < i < len(PROB) for i in cuts)
            or tuple(sorted(set(cuts))) != cuts):
        raise ValueError("use strictly increasing interior cuts")
    edges = (0, *cuts, len(PROB))
    levels, kl = [], []
    regret = F(0)
    for start, stop in zip(edges, edges[1:]):
        weights, probabilities = counts[start:stop], PROB[start:stop]
        q = sum(n * p for n, p in zip(weights, probabilities)) / sum(weights)
        levels.append(q)
        for n, p in zip(weights, probabilities):
            kl.append(n * (float(p) * log(p / q) + float(1 - p) * log((1 - p) / (1 - q))))
            regret += n * (value(p, window) - value(q, window))
    return dict(cuts=cuts, levels=tuple(levels), kl=fsum(kl) / sum(counts),
                regret=regret / sum(counts))


def frontier(k, counts=COUNTS, window=WINDOW):
    """Exhaust all k-cell monotone encoders, using lexical tie breaking."""
    if type(k) is not int or not 1 <= k <= len(PROB):
        raise ValueError("use 1 to 7 memory states")
    choices = [costs(c, counts, window)
               for c in combinations(range(1, len(PROB)), k - 1)]
    return {metric: min(choices, key=lambda x: (x[metric], x["cuts"]))
            for metric in ("kl", "regret")}


def screening(n=16, tests=224, alpha=.05):
    """Check if any improvement could clear a fixed Hoeffding lower bound.

    Independent unit = one person. Average that person's prediction losses
    before comparing rules. With responses clipped to [.05, .95], a
    difference of two negative log losses is bounded by +/- ln(19).
    No distributional assumptions can rescue an algebraically empty gate.
    """
    if type(n) is not int or n <= 0 or type(tests) is not int or tests <= 0 or not 0 < alpha < 1:
        raise ValueError("invalid sample size, family or level")
    limit = log(19)
    radius = limit * sqrt(2 * log(tests / alpha) / n)
    return dict(limit=limit, radius=radius, can_clear=radius < limit)


def demo():
    return {
        "synthetic_counts": COUNTS,
        "signal": signal_example(),
        "encoders": {k: frontier(k) for k in (1, 2, 4, 7)},
        "feasibility": screening(),
    }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, default=float, allow_nan=False))
