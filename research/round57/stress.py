"""Exact synthetic source-control diagnostic. No fitting, participants or timestamps.

A previously committed binary report can be copied, independently corroborated
or contradicted by a later version of the same source. The policy observes the
source key and reported bit, never whether a revision is true. At horizon h
the first h-1 fresh responses are available to all arms. Interventions do not
change the generated outcomes. Fees are hypothetical, not metered runtime.
"""
from itertools import product
from math import fsum

HISTORY = (1, 2, 5)
KINDS = ("copy", "independent", "fix", "false_fix")
REGIMES = ("stable", "reversal")
PROBE_MICRO = 5
WRITE_MICRO = 25
ARMS = ("append", "source")


def forecast(history):
    """R55/R56 smoothed five-write window."""
    recent = history[-5:]
    return (1 + sum(recent)) / (3 + len(recent))


def revise(history, key, bit, arm):
    """Replace version in place. No recency refresh on duplicate or revision."""
    if not history or key not in range(len(history) + 1) or bit not in (0, 1):
        raise ValueError("bad source update")
    if arm == "ignore":
        return history, 0
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm == "append" or key == len(history):
        return history + (bit,), PROBE_MICRO + WRITE_MICRO
    if history[key] == bit:
        return history, PROBE_MICRO
    return history[:key] + (bit,) + history[key + 1:], PROBE_MICRO + WRITE_MICRO


def generate(n, kind, regime):
    """Integer masses, with equal mixture of 1/5 and 4/5 type probabilities."""
    if n not in HISTORY or kind not in KINDS or regime not in REGIMES:
        raise ValueError("unknown design cell")
    # First n independent records, possibly one additional source, then two
    # future bits. Integrate the third outcome analytically at prediction time.
    size = n + (kind == "independent") + 2
    for p in (1, 4):
        q = p if regime == "stable" else 5 - p
        probabilities = (p,) * (size - 1) + (q,)
        for bits in product((0, 1), repeat=size):
            mass = 1
            for chance, bit in zip(probabilities, bits, strict=True):
                mass *= chance if bit else 5 - chance
            history = bits[:n]
            bit = history[0]
            key = 0
            if kind == "fix":
                history = (1 - bit,) + history[1:]
            elif kind == "false_fix":
                bit = 1 - bit
            elif kind == "independent":
                key, bit = n, bits[n]
            yield mass, history, key, bit, bits[-2:], (p / 5, q / 5, q / 5)


def cell(n, kind, regime):
    """Positive values favor the update over ignoring the packet. Sum 3 steps."""
    rows = {a: [] for a in ARMS}
    for mass, history, key, bit, later, rates in generate(n, kind, regime):
        windows = [later[:h] for h in range(3)]
        ref = [forecast(history + more) for more in windows]
        for arm in ARMS:
            after, fee = revise(history, key, bit, arm)
            # E[Brier] = p(1-p) + (forecast-p)^2. Common noise cancels.
            gain = tuple(((ref[h] - p)**2 - (forecast(after + windows[h]) - p)**2)
                         * 1e6 for h, p in enumerate(rates))
            rows[arm].append((mass, gain, fee))
    result = {}
    for arm, values in rows.items():
        total = sum(r[0] for r in values)
        if total != 2 * 5 ** (n + (kind == "independent") + 2):
            raise ValueError("incomplete mixture")
        steps = [fsum(m * g[h] for m, g, _ in values) / total for h in range(3)]
        cost = fsum(m * c for m, _, c in values) / total
        net = fsum(steps) - cost
        loss_mass = sum(m for m, g, c in values if fsum(g) < c) / total
        result[arm] = dict(raw_by_step=[round(x, 6) for x in steps],
                           fee_micro=cost, net_three=round(net, 6),
                           negative_path_mass=round(loss_mass, 8))
    return result


def report():
    return {
        "scope": "Exact synthetic expectation only, no empirical safety or cost pass",
        "unit": "micro-Brier, gain relative to ignore, fee paid once per packet",
        "process": "equal latent p=.2/.8, reversal flips p after forecast one",
        "risk": "negative conditional-risk sum mass, not realized individual harm",
        "cells": {f"{n}_{kind}_{regime}": cell(n, kind, regime)
                  for n, kind, regime in product(HISTORY, KINDS, REGIMES)},
    }


if __name__ == "__main__":
    import json
    print(json.dumps(report(), sort_keys=True, indent=2))
