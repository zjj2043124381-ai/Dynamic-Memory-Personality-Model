"""Finite-sample identification of binary choices with and without a prior probe.

Synthetic, independent cells. Endpoints are attainable counts, not confidence
limits. A probe may change a response even when the stored trace is unchanged.
"""
from __future__ import annotations

import json
from collections import Counter
from itertools import product
from math import exp, fsum, log


def _count(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def count_bounds(
    positive: int,
    observed: int,
    total: int,
    *,
    errors: int = 0,
    changed: int = 0,
    monotone: bool = False,
) -> tuple[int, int]:
    """Bound unprobed successes for a cell with at most 'errors' flipped labels.

    At most 'changed' people react to the probe, including absent people. Under
    monotonicity it may create a success but cannot suppress one. Set changed=0
    for a direct measurement. Error and reaction budgets are independent caps.
    """
    for key, value in (("positive", positive), ("observed", observed), ("total", total),
                       ("errors", errors), ("changed", changed)):
        _count(value, key)
    if not 0 <= positive <= observed <= total or total == 0:
        raise ValueError("require 0 <= positive <= observed <= total and total > 0")
    if errors > observed or changed > total or type(monotone) is not bool:
        raise ValueError("invalid error, reaction or monotonicity specification")
    low = max(0, positive - errors - changed)
    high = min(total, positive + errors + total - observed + (0 if monotone else changed))
    return low, high


def _difference(treated: tuple[int, int], control: tuple[int, int]) -> tuple[int, int]:
    """Subtract two independent count intervals with the same denominator."""
    return treated[0] - control[1], treated[1] - control[0]


def _sign(interval: tuple[int, int]) -> str:
    lo, hi = interval
    return "positive" if lo > 0 else "negative" if hi < 0 else "includes_zero"


def shared_bounds(
    cells: tuple[int, int, int, int],
    observed: int,
    total: int,
    budget: int,
) -> tuple[int, int]:
    """Sharp interaction in counts for equal cells with a pooled label budget.

    Cell order is control/direct, treatment/direct, control/probed,
    treatment/probed. Missing labels are unrestricted, not billed as errors.
    """
    _count(budget, "budget")
    if len(cells) != 4:
        raise ValueError("expected four success counts")
    for x in cells:
        count_bounds(x, observed, total)
    if budget > 4 * observed:
        raise ValueError("budget exceeds all recorded labels")
    a, b, c, d = cells
    contrast = a - b - c + d
    radius = 2 * (total - observed) + budget
    return max(-2 * total, contrast - radius), min(2 * total, contrast + radius)


def shared_census() -> list[dict]:
    """Pool up to four errors; count each distinct observed/true vector once."""
    # To reach z successes from x, first fill the one missing label freely.
    # Convolve the resulting minimum costs, not the number of editing paths.
    single = Counter(max(0, x - z, z - x - 1) for x in range(6) for z in range(7))
    ways = Counter({0: 1})
    for _ in range(4):
        next_cost = Counter()
        for cost, mult in ways.items():
            for extra, count in single.items():
                next_cost[cost + extra] += mult * count
        ways = next_cost

    rows = []
    for budget in range(5):
        signs = Counter(_sign(shared_bounds(xs, 5, 6, budget))
                        for xs in product(range(6), repeat=4))
        rows.append(dict(budget=budget, signs=signs,
                         compatible_quadruples=sum(ways[c] for c in range(budget + 1))))
    return rows


def order_census() -> dict:
    """Exhaust all observable counts in a fixed group-by-probe design.

    Cells are control/direct, treatment/direct, control/probed, treatment/probed.
    Each cell has six units, five records and at most one erroneous label.
    For interaction we want the actual probed responses, so there is no
    counterfactual correction for reactivity inside the four cells.
    """
    cells = [count_bounds(x, 5, 6, errors=1) for x in range(6)]
    contrasts = {(a, b): _difference(cells[b], cells[a])
                 for a, b in product(range(6), repeat=2)}
    pairs = Counter(_sign(interval) for interval in contrasts.values())
    interactions = Counter(_sign(_difference(probed, direct))
                           for direct, probed in product(contrasts.values(), repeat=2))
    # Each observed cell can admit multiple true totals. Count pairs of
    # (observed vector, true vector), not people or equally probable worlds.
    compatible = sum(high - low + 1 for low, high in cells)
    example = [0, 4, 1, 5]
    direct, probed = contrasts[0, 4], contrasts[1, 5]
    return dict(
        people_per_cell=6, observed_per_cell=5, errors_per_cell=1,
        observed_pairs=len(contrasts), compatible_pairs=compatible**2,
        sign_of_group_difference=pairs,
        positive_control_treatment_pairs=[key for key, v in contrasts.items() if v[0] > 0],
        observed_quadruples=len(contrasts)**2,
        compatible_quadruples=compatible**4, sign_of_interaction=interactions,
        example=dict(observed=example, direct=direct, probed=probed,
                     interaction=_difference(probed, direct)),
    )


def study() -> dict:
    """Two witnesses share the same probed outcomes and missingness."""
    # The last unit in each group is unobserved. Fix even its probed outcome
    # across the two worlds, so completing the follow-up cannot resolve them.
    control = (0, 0, 1)
    treated = (1, 1, 1)
    witnesses = []
    for unprobed in ((1, 0, 1), (0, 0, 0)):
        witnesses.append(dict(
            control_unprobed=control, treatment_unprobed=unprobed,
            treatment_reactors=sum(a != b for a, b in zip(treated, unprobed)),
            unprobed_difference=sum(unprobed) - sum(control),
        ))

    def difference(h1: int, h0: int, monotone: bool) -> tuple[int, int]:
        return _difference(count_bounds(sum(treated[:2]), 2, 3, changed=h1, monotone=monotone),
                           count_bounds(sum(control[:2]), 2, 3, changed=h0, monotone=monotone))

    return dict(
        synthetic=True, units="count differences; divide by people_per_cell for rates",
        probe_only=dict(people_per_cell=3, observed_per_cell=2,
                        control_probed=control, treatment_probed=treated,
                        probed_difference=sum(treated) - sum(control),
                        unrestricted=difference(3, 3, False),
                        monotone=difference(3, 3, True),
                        monotone_one_treatment_reactor=difference(1, 3, True),
                        witnesses=witnesses),
        randomized_order=order_census(), shared_label_budgets=shared_census(),
    )


def readout_demo() -> dict:
    """Hold the old target's (4, 2) counts fixed. Vary only reading conditions."""
    base = log(4/2)
    layouts = tuple(product((-1, 1), repeat=3))
    histories = (6, 4, 2)
    times = (.1, 1.1, 4.1)
    distances = {"B": 0., "C": 1., "A": 4.}

    def probability(z):
        return 1 / (1 + exp(-z))

    def arm(relation, gain, probes=()):
        # All probe choices are integrated out, including the unfavorable ones.
        def path(bias, offset, remaining):
            if not remaining:
                return probability(base + bias + 2*relation*gain + offset)
            when, *rest = remaining
            p = probability(base + bias + 2*relation*2**(-when) + offset)
            return p*path(bias, offset + 1, rest) + (1-p)*path(bias, offset - 1, rest)
        return fsum(path(.15*s + .10*l + .25*k, 0., probes)
                    for s, l, k in layouts) / len(layouts)

    def effect(gain, probes=()):
        control = arm(0., gain, probes)
        return [arm((2*k - 8)/10, gain, probes) - control for k in histories]

    def key_artifact(slope):
        # Event/control arms put the favorable key on 75%/25% of trials.
        shift = fsum(probability(base + .15*s + .10*l + slope)
                     - probability(base + .15*s + .10*l - slope)
                     for s, l in product((-1, 1), repeat=2)) / 8
        return [shift, 0., -shift]

    context = {name: effect(2**(-.1 - distance)) for name, distance in distances.items()}
    delay = [effect(2**(-time)) for time in times]
    return dict(synthetic=True, same_category_pairs=histories, old_counts=(4, 2),
                control=arm(0., 0.), context_only=context, time_only=delay,
                times=times, fixed_preference=effect(0.),
                late_after_probes=[effect(2**(-4.1), p) for p in ((), (.08,), (.04, .08))],
                unbalanced_keys=key_artifact(.25), stronger_key_bias=key_artifact(.65))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readout", action="store_true", help="fixed-memory counterexample")
    result = readout_demo() if parser.parse_args().readout else study()
    print(json.dumps(result, allow_nan=False, indent=2))
