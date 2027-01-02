"""R63 exploratory synthetic bounds. No human inputs, fitted models or action logs.

All gain numbers are micro-Brier versus the named reference. Positive helps.
Charges in the repair example are hypothetical, separate from the human
protocol. School comparisons already include prediction fees. Resource prices
are independent abstract units. No result here counts toward the release gates.
"""

from fractions import Fraction as F
from itertools import combinations, product
from math import ceil


# Exactly two distinct positions receive one additive repair each. No spillover.
# Simultaneously attaining both upper gains is deliberately optimistic.
INITIAL = (-200, -140, -60, -5, 5, 10, 30, 80, 100, 120)
GROSS = (90, 160, 100, 15, 150, 80, 30, 20, 10, 5)
FEE = 10
PAIRS = tuple(combinations(range(10), 2))


def repair(pair, scale=1):
    """Zero-based positions. Return mean gain, harm count and signed tail loss."""
    scale = F(str(scale)) if isinstance(scale, float) else F(scale)
    if pair not in PAIRS or scale < 0:
        raise ValueError("two different ordered positions and nonnegative scale required")
    gains = list(INITIAL)
    for i in pair:
        gains[i] += scale * GROSS[i] - FEE
    return (F(sum(gains), 10), sum(g < 0 for g in gains), -F(sum(sorted(gains)[:2]), 2))


def passes(metrics):
    mean, harmed, tail = metrics
    return mean >= 4 and harmed <= 2 and tail <= 80


def scale_needed(pair):
    """Exact minimum multiplier >= 1 for this pair, or None for an empty ray.

    Feasibility can change only at zero crossings, the mean gate or a
    two-person sum gate. The two smallest outcomes satisfy the tail gate iff
    every pair sums to at least -160. Every slope is nonnegative.
    """
    start = [v - FEE * (i in pair) for i, v in enumerate(INITIAL)]
    slope = [v * (i in pair) for i, v in enumerate(GROSS)]
    cuts = {F(1), F(40 - sum(start), sum(slope))}
    cuts.update(F(-start[i], slope[i]) for i in pair)
    for i, j in PAIRS:
        if slope[i] + slope[j]:
            cuts.add(F(-160 - start[i] - start[j], slope[i] + slope[j]))
    return next((a for a in sorted(cuts) if a >= 1 and passes(repair(pair, a))), None)


def frontier(scale):
    rows = {pair: repair(pair, scale) for pair in PAIRS}
    best = []
    for (i, j), (mean, count, tail) in rows.items():
        if any(m >= mean and h <= count and t <= tail and (m, h, t) != (mean, count, tail)
               for m, h, t in rows.values()):
            continue
        best.append(dict(positions=[i + 1, j + 1], mean=float(mean),
                         harm=count / 10, tail=float(tail)))
    eligible = [t for m, h, t in rows.values() if m >= 4 and h <= 2]
    return dict(pairs=len(rows), joint=sum(map(passes, rows.values())),
                min_tail_after_mean_harm=float(min(eligible)) if eligible else None,
                nondominated=best)


# Each tuple is (school, previous distractor distance in days, observed count,
# delayed count, observed mean gain of old source A over recent source B).
# Delayed labels have gains in [-40, 40]. No exchangeability assumed.
CELLS = (("A", 1, 90, 10, 8), ("A", 7, 10, 90, 10),
         ("B", 1, 10, 90, -20), ("B", 7, 90, 10, -18))


def delay_bounds(delta=None):
    """Sharp marginal ranges from the 16 corners of a four-cell box.

    Optional sensitivity bound |delayed mean - observed mean| <= delta,
    intersected with the original support. No claim of simultaneous attainment
    across different objectives. This is a mean contrast, not a causal effect.
    """
    if delta is not None:
        delta = F(delta)
    if delta is not None and delta < 0:
        raise ValueError("negative deviation bound")
    box = [(-40, 40) if delta is None else
           (max(-40, v - delta), min(40, v + delta)) for _, _, _, _, v in CELLS]
    corners = []
    for delayed in product(*box):
        short, long = [
            F(sum(n * v + d * z for (_, day, n, d, v), z in zip(CELLS, delayed)
                  if day == gap), sum(n + d for _, day, n, d, _ in CELLS if day == gap))
            for gap in (1, 7)]
        # Four equal 100-person cells.
        corners.append((short, long, short - long, (short + long) / 2))
    return {key: [float(min(x)), float(max(x))]
            for key, x in zip(("short", "long", "short_minus_long", "overall"), zip(*corners))}


def feedback():
    short, long = [
        F(sum(n * v for _, day, n, _, v in CELLS if day == gap),
          sum(n for _, day, n, _, _ in CELLS if day == gap))
        for gap in (1, 7)]
    standardized = [sum(v for _, day, _, _, v in CELLS if day == gap) / 2
                    for gap in (1, 7)]
    return dict(cells=[list(c) for c in CELLS], support=[-40, 40],
                visible_overall=sum(n * v for _, _, n, _, v in CELLS)
                / sum(n for _, _, n, _, _ in CELLS),
                visible_short=float(short), visible_long=float(long),
                visible_difference=float(short - long), standardized=standardized,
                full=delay_bounds(), sensitivity={str(d): delay_bounds(d)["short_minus_long"]
                                                for d in (0, 1, 2, 3, 10)})


# Full coverage. Deployment holds A:B at 16:3 while C's population share varies.
SIZES = (800, 150, 50)
GAINS = {"window": (80, 10, -150), "logit": (60, -5, -80)}
# One fit + k services for EACH matched pair separately. CPU is equal.
PRICES = {"candidate": (30, (7, 8, 8)), "window": (20, (8, 8, 9)),
          "logit": (25, (9, 9, 9))}


def school_gain(reference, c):
    if not 0 <= c <= 1:
        raise ValueError("invalid C share")
    a, b, worst = GAINS[reference]
    return F(16 * a + 3 * b, 19) * (1 - F(c)) + F(c) * worst


def budget(reference, candidate=PRICES["candidate"]):
    """First k >= 1 for non-overspend, None if any pair can never pass.

    The synthetic candidate service prices are no higher than either control.
    """
    fit, costs = candidate
    other_fit, other = PRICES[reference]
    saving = [b - a for a, b in zip(costs, other, strict=True)]
    if min(saving) < 0:
        raise ValueError("non-monotone cost case outside this fixture")
    diff = fit - other_fit
    first = [1 if diff <= 0 else ceil(F(diff, x)) if x else None for x in saving]
    return dict(first_deployment_gaps=[diff - x for x in saving], min_k_by_pair=first,
                min_k_all=None if None in first else max(first))


def schools():
    rows = {}
    for name, gains in GAINS.items():
        intercept = school_gain(name, 0)
        threshold = intercept / (intercept - school_gain(name, 1))
        rows[name] = dict(
            gains=list(gains), equal=sum(gains) / 3, worst=min(gains),
            pooled=sum(n * g for n, g in zip(SIZES, gains)) / sum(SIZES),
            positive_below_c=str(threshold),
            at_03145=float(school_gain(name, F(3145, 10000))),
            original=budget(name),
            cheaper_fit=budget(name, (20, (7, 8, 8))),
            cheaper_service=budget(name, (30, (7, 7, 8))))
    return dict(counts=list(SIZES), fixed_full_coverage=True, comparisons=rows)


def report():
    required = [a for p in PAIRS if (a := scale_needed(p)) is not None]
    return dict(status="PARTIAL", release="BLOCKED", synthetic=True, exploratory=True,
                gains="micro-Brier, positive is better. Resource prices separate.",
                repair=dict(initial=list(INITIAL), gross=list(GROSS), action_fee=FEE,
                            criteria="Mean >=4, strictly negative fraction <=.2, "
                                    "negative mean of two lowest gains <=80.",
                            positions="one-based, exactly two repairs",
                            full=frontier(1), scaled_70=frontier(F(7, 10)),
                            min_joint_multiplier=str(min(required)) if required else None),
                delayed_feedback=feedback(), school_shift=schools())
