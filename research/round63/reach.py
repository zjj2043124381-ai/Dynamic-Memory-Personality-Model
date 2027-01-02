"""Independent, synthetic R63 reachability experiment. No input data or fitting.

All decisions see the planned calendar, available hits and matured own feedback.
A hit carries a proposed direction. Whether that sign was right is known only
after acting. A skipped event cannot be used to predict its own correctness.
Integer risk units are 10^-12 Brier. Exports use micro-Brier per participant.
"""
import json
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import prod
from typing import NamedTuple


U = 10**6
FEE, CAP, LIMIT = 30*U, 1500*U, 3500*U
# Calibration is a fixed synthetic reference, independent of the evaluation tree.
HIT, RIGHT = Fraction(15, 20), Fraction(14, 20)
GATE = Fraction(1, 5)
DOSE = 450  # probability in millionths
RULES = ("stop", "static", "one", "multi")


def delta(p, step, y):
    """Charged gap for an intervention. All three inputs are integers."""
    if y not in (0, 1) or not 0 <= p <= U or not 0 <= p+step <= U or not step:
        raise ValueError("invalid update")
    return step*(2*(p-y*U)+step)+FEE


HIT_GAIN = -delta(U//2, DOSE, 1)
MISS_COST = delta(U//2, DOSE, 0)


def feasible(gap, spent):
    return 0 < gap <= CAP-MISS_COST and spent+MISS_COST <= LIMIT


def settle(gap, spent, right):
    change = -HIT_GAIN if right else MISS_COST
    return gap+change, spent+max(change, 0)


@lru_cache(maxsize=512)
def quote(gap, spent, slots, hit_now=True):
    """P(cross to nonpositive) under the static continuation in calibration.

    slots includes the current planned date. Assume prompt feedback in
    calibration, even when actual arrivals are delayed. No realised future
    latency, support or signs enter the forecast.
    """
    if gap <= 0:
        return Fraction(1)
    if slots <= 0 or not feasible(gap, spent):
        return Fraction(0)
    if not hit_now:
        return (HIT*quote(gap, spent, slots)
                + (1-HIT)*quote(gap, spent, slots-1, False))
    return sum(mass*quote(*settle(gap, spent, ok), slots-1, False)
               for ok, mass in ((True, RIGHT), (False, 1-RIGHT)))


class Path(NamedTuple):
    gap: int
    spent: int
    actions: tuple
    eligible: int
    first_quote: Fraction | None


def play(start, events, delay, rule):
    """At t=2,4,6 after the initial intervention. No pending sign is read."""
    if delay not in (1, 2) or rule not in RULES:
        raise ValueError("unsupported design")
    gap, spent = start, max(0, start)
    last, eligible, prediction = 0, 0, None
    actions = []
    for t, result in enumerate(events, 1):
        # The previous action's outcome is unobservable through its arrival.
        if 2*t <= 2*last + delay or result is None:
            continue
        if not feasible(gap, spent):
            continue
        eligible += 1
        if rule == "stop" or (rule == "one" and gap > HIT_GAIN):
            continue
        if rule == "multi" and not actions:
            possibility = quote(gap, spent, len(events)-t+1)
            if possibility < GATE:
                continue
            prediction = possibility
        # Multi commits to all subsequent feasible slots, exactly as quoted.
        last = t
        actions.append(t)
        gap, spent = settle(gap, spent, result)
    return Path(gap, spent, tuple(actions), eligible, prediction)


def oracle(start, events, delay):
    """Ex post minimum over all feasible subsets, no hindsight sign flips."""
    def solve(gap, spent, t):
        if t > len(events) or not feasible(gap, spent):
            return gap
        best = solve(gap, spent, t+1)
        if events[t-1] is not None:
            moved = settle(gap, spent, events[t-1])
            best = min(best, solve(*moved, t+delay))
        return best
    return solve(start, max(start, 0), delay)


def controls(start, events, actions):
    """Hold every slot and dose fixed. Flipping may violate the eligibility rule."""
    gap, spent = start, max(start, 0)
    invalid = 0
    for t in actions:
        if events[t-1] is None:
            raise ValueError("absent hit")
        invalid += int(not feasible(gap, spent))
        gap, spent = settle(gap, spent, not events[t-1])
    # Fair independent signs, linearity for mean loss only.
    fair = start+len(actions)*(MISS_COST-HIT_GAIN)//2
    return gap, invalid, fair


def tree(slots, world):
    """Integer probability masses. Each calendar date has support 30/40."""
    if slots not in (1, 3) or world not in ("stable", "noise", "reversal"):
        raise ValueError("unsupported tree")
    axes = []
    for j in range(slots):
        good = 15 if world == "noise" else 9 if world == "reversal" and j else 21
        axes.append(((None, 10), (True, good), (False, 30-good)))
    for p, successes in ((250000, 7), (500000, 12)):
        for y, weight in ((1, successes), (0, 20-successes)):
            for draw in product(*axes):
                yield p, y, tuple(i for i, _ in draw), weight*prod(w for _, w in draw)


def tail(histogram):
    """Upper 5% expected loss, exact weighted fractional quantile."""
    mass = remaining = sum(histogram.values())
    total = 0
    for gap, count in sorted(histogram.items(), reverse=True):
        w = min(20*count, remaining)
        total += w*gap
        remaining -= w
        if not remaining:
            return total/(mass*U)
    raise ValueError("empty distribution")


def cell(slots, delay, world):
    weight = 40**(slots+1)
    totals, hist, calibration = {}, {}, {}
    observed = opportunities = bad = no_hit = no_ready = bad_no_ready = 0
    for p, y, events, w in tree(slots, world):
        observed += w
        opportunities += w*sum(e is not None for e in events)
        bad += w*(y == 0)
        # Post hoc opportunity denominators only. Imagine waiting throughout.
        no_hit += w*all(x is None for x in events)
        absent = not any(x is not None and 2*t > delay
                         for t, x in enumerate(events, 1))
        no_ready += w*absent
        bad_no_ready += w*(absent and y == 0)
        for dose, label in ((1200, "full"), (600, "early")):
            initial = delta(p, dose, y)
            ideal = oracle(initial, events, delay)
            for rule in RULES:
                key = label+"_"+rule
                path = play(initial, events, delay, rule)
                if path.gap < ideal:
                    raise ValueError("infeasible oracle")
                hist.setdefault(key, Counter())[path.gap] += w
                a = totals.setdefault(key, Counter())
                a["actions"] += w*len(path.actions)
                a["none_eligible"] += w*(y == 0 and not path.eligible)
                a["eligible"] += w*path.eligible
                a["helped"] += w*(path.gap < initial)
                a["correct"] += w*sum(events[t-1] for t in path.actions)
                if path.first_quote is not None:
                    c = calibration.setdefault(key, Counter())
                    c["reached"] += w
                    c["predicted"] += w*path.first_quote
                    c["actual"] += w*(path.gap <= 0)
                    rev, invalid, fair = controls(initial, events, path.actions)
                    c["reverse_change"] += w*(rev-path.gap)
                    c["invalid"] += w*invalid
                    c["fair_change"] += w*(fair-path.gap)
            hist.setdefault(label+"_oracle", Counter())[ideal] += w
    if observed != weight:
        raise ValueError("probability mass")
    out = {}
    for key, dist in sorted(hist.items()):
        harm = sum(w for gap, w in dist.items() if gap > 0)
        m = out[key] = dict(mean=sum(v*w for v, w in dist.items())/(weight*U),
                            worst5=tail(dist), harm=harm/weight, repaired=(bad-harm)/bad)
        if key not in totals:
            continue
        counts = totals[key]
        n = counts["actions"]
        m.update(eligible=counts["eligible"]/weight, actions=n/weight,
                 no_eligible_if_harmed=counts["none_eligible"]/bad,
                 fees=30*(1+n/weight),
                 helped=counts["helped"]/weight, correct=counts["correct"]/n if n else None)
        if not key.endswith("_multi"):
            continue
        checked = calibration.get(key, {})
        k = checked.get("reached", 0)
        m.update(reached=k/weight, predicted=float(checked["predicted"]/k) if k else None,
                 actual=checked["actual"]/k if k else None,
                 reverse_minus_policy=checked.get("reverse_change", 0)/(U*weight),
                 reverse_invalid=checked.get("invalid", 0)/weight,
                 fair_minus_policy=checked.get("fair_change", 0)/(U*weight),
                 matched_return_fee=30*n/weight, matched_return_dose=DOSE*n/(U*weight))
    return dict(expected_hits=opportunities/weight, initially_harmed=bad/weight,
                no_hit=no_hit/weight, no_ready=no_ready/weight,
                no_ready_if_harmed=bad_no_ready/bad, arms=out)


def matrix():
    """Regenerate the full 12 x 10 aggregate table with integer path masses."""
    return {f"{s}slots_d{d}_{w}": cell(s, d, w)
            for s, d, w in product((1, 3), (1, 2), ("stable", "noise", "reversal"))}


def hindsight():
    """A three-slot counterexample with guaranteed hits and 60% correct."""
    actual = ideal = got = possible = 0
    for events in product((True, False), repeat=3):
        mass = prod(3 if ok else 2 for ok in events)
        gap = play(500*U, events, 1, "static").gap
        best = oracle(500*U, events, 1)
        actual += mass*gap
        ideal += mass*best
        got += mass*(gap <= 0)
        possible += mass*(best <= 0)
    return dict(online_repair=got/125, oracle_repair=possible/125,
                online_mean=actual/(125*U), oracle_mean=ideal/(125*U))


def report():
    """Small exact trees. Only aggregate results. No population inference."""
    table = matrix()
    body = json.dumps(table, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return dict(
        status="PARTIAL", release="BLOCKED", synthetic=True, exploratory=True,
        matrix_sha256=sha256(body.encode()).hexdigest(), hindsight=hindsight(),
        units="Cumulative charged excess over no action in micro-Brier per person. "
              "Upper 5% by person mass, no normalization for planned length.",
        design="Equal mass first p=.25 or .5, first upward .0012 or early .0006; "
               "P(y=1)=.35 or .60 respectively for the two p values, independent of dose. "
               "Then p=.5, .00045 per hit, 30 micro per action. "
               "1 or 3 planned slots at 2-step intervals. Feedback delay 1 or 2, strict. "
               "Independent .75 hit probability. Conditional direction correctness "
               ".70 stable, .50 noise, .70 then .30 reversal. Calibrated on synthetic "
               "15/20 and 14/20 design frequencies, assumes prompt feedback regardless "
               "of actual delay. Realized opportunities and oracle are held out of quote.",
        rules="After the first move, eligible requires a hit with prior feedback, positive "
              "gap and prospective worst loss within 1500 signed and 3500 gross. "
              "Stop abstains, static takes every eligible move, one requires potential "
              "immediate break-even. Multi begins at >=.20 forecast chance of eventual "
              "repair then takes all eligible returns. Oracle skips with hindsight.",
        metrics="Repaired among initially harmed, helped among all, correct among actions, "
                "predicted and actual crossing among multi starters. Eligibility and action "
                "counts per person depend on prior policy. No hit and no ready are "
                "post hoc, pre-risk fractions assuming no further actions. Fees include "
                "the initial action. Frozen opposite and fair signs "
                "match multi actions, doses and fees for each path. Reverse invalid counts "
                "ineligible forced returns. All arms except frozen controls may differ in "
                "fees and exposure. No inference about compute parity, real users or effects.",
        cells={key: table[key] for key in ("3slots_d1_stable", "3slots_d1_reversal")},
        strata={key: dict(no_hit=row["no_hit"], no_ready=row["no_ready"],
                          policy=row["arms"]["early_multi"])
                for key, row in table.items() if key not in ("3slots_d1_stable", "3slots_d1_reversal")})
