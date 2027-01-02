"""Post hoc R61 PISA repair audit. All proposals come from ONE original walk.

Direction controls hold people, dates, dose and synthetic fees fixed. The time
placebo reallocates the original signed doses only within each person's original
registered opportunities. All controls can use future-dependent masks and can
violate the repair rule. None is a deployable policy or a compute-cost claim.
"""
from __future__ import annotations

from collections import Counter
from itertools import product
from math import ceil, fsum
from random import Random
from statistics import fmean
from typing import NamedTuple

from dmpm import permission_memory as m

CAP = .0015
SEED_SIGN, SEED_TIME = 62035, 62036
EPS = 1e-14


class Event(NamedTuple):
    time: int
    p: float
    y: int
    sign: int


def _delta(p, q, y):
    return (q-y)**2 + m.FEE - (p-y)**2


def _change(event, sign):
    p = event.p
    q = p + sign * m.RESUME
    if sign not in (-1, 1) or not 0 <= q <= 1:
        raise ValueError("invalid direction or dose")
    bound = max(_delta(p, q, y) for y in (0, 1))
    return _delta(p, q, event.y), bound


def _mask(path):
    """Use past revealed gap and prospective worst case before each admission."""
    candidates, chosen = [], []
    if not path or path[0][1].why != "first" or path[0][3] != m.FEE:
        raise ValueError("missing first move")
    for t, (p, action, y, fee) in enumerate(path, 1):
        if not fee:
            if p != action.p:
                raise ValueError("uncharged movement")
            continue
        if fee != m.FEE or y not in (0, 1):
            raise ValueError("wrong charge or label")
        if t == 1:
            if action.p not in (p - m.INITIAL, p + m.INITIAL):
                raise ValueError("wrong initial dose")
            start = gap = _delta(p, action.p, y)
            continue
        sign = 1 if action.p > p else -1
        if action.why != "recover" or action.p != p + sign*m.RESUME:
            raise ValueError("nonregistered recovery")
        proposal = Event(t, p, y, sign)
        candidates.append(proposal)
        realized, bound = _change(proposal, sign)
        if 0 < gap <= CAP-bound:
            chosen.append(proposal)
            gap += realized
    return start, candidates, chosen


def _evaluate(start, length, slots, signs):
    """Keep the mask frozen even if the altered path violates the cap."""
    gap, positive = start, max(start, 0.)
    invalid = reserve_breach = actual_breach = positive_breach = 0
    for event, sign in zip(slots, signs, strict=True):
        delta, bound = _change(event, sign)
        invalid += int(not (0 < gap <= CAP-bound))
        reserve_breach += int(gap > CAP-bound)
        positive_breach += int(positive + max(0., bound) > m.LIMIT + EPS)
        gap += delta
        positive += max(0., delta)
        actual_breach += int(gap > CAP + EPS)
    return dict(gap=gap/length, harmed=int(gap/length > EPS),
                newly_harmed=int(start <= 0 < gap), repaired=int(gap <= 0 < start),
                better=int(gap < start-EPS), worse=int(gap > start+EPS),
                invalid_steps=invalid, invalid_people=int(invalid > 0),
                reserve_breaches=reserve_breach, realized_breaches=actual_breach,
                positive_budget_breaches=positive_breach)


def _tails(supports):
    """E[empirical upper 5% mean] and E[max], over independent person draws.

    For each threshold, convolve the independent per-person probabilities
    of reaching it. Truncating the count at ceil(n/20) preserves both
    E[min(count,n/20)] and P(count>0). Integrate between adjacent support
    points, allowing fractional last-person weight and negative losses.
    """
    if not supports or not all(supports):
        raise ValueError("empty support")
    values = sorted({v for row in supports for v in row})
    mass = len(supports)/20
    limit = ceil(mass)
    tail, maximum = [values[0]], [values[0]]
    for low, high in zip(values, values[1:]):
        dist = [1.] + [0.]*limit
        for row in supports:
            prob = sum(v >= high for v in row)/len(row)
            if prob:
                dist[-1] += dist[-2]*prob
                for j in range(limit-1, 0, -1):
                    dist[j] += (dist[j-1]-dist[j])*prob
                dist[0] *= 1-prob
        tail.append((high-low)*fsum(min(i, mass)*p for i, p in enumerate(dist))/mass)
        maximum.append((high-low)*(1-dist[0]))
    return fsum(tail), fsum(maximum)


def _summarize(samples, count):
    # Every person receives equal weight, regardless of their number of signs.
    support = [[case["gap"] for case in row] for row in samples]
    tail, maximum = _tails(support)
    counts = {key: fsum(fmean(case[key] for case in row) for row in samples)
              for key in samples[0][0] if key != "gap"}
    return dict(recoveries=count, recovery_fees=count*m.FEE,
                recovery_dose=count*m.RESUME, mean_gain=-fmean(map(fmean, support)),
                tail=tail, maximum=maximum, harm_rate=counts["harmed"]/len(samples),
                **counts)


def _audit(paths):
    rng, clock = Random(SEED_SIGN), Random(SEED_TIME)
    names = ("first_stop", "capped_repair", "opposite", "seeded_sign",
             "fair_expectation", "shuffled_time")
    buckets = {name: [] for name in names}
    histogram = Counter()
    best_valid, best_any = [], []
    no_slot = favorable_still_harmed = 0
    total = registered = movable = swapped = changed = reassigned = 0
    for path in paths:
        start, available, chosen = _mask(path)
        n = len(chosen)
        histogram[str(n)] += 1
        total += n
        registered += len(available)
        movable += int(0 < n < len(available))
        original = tuple(e.sign for e in chosen)
        no_slot += int(start > 0 and not n)
        # A deliberately optimistic lower bound for these frozen directions:
        # every recovery receives the outcome most favorable to that dose.
        # Earlier labels would in reality change later probabilities and slots.
        favorable = start + fsum(min(_delta(e.p, e.p + m.RESUME*e.sign, y)
                                      for y in (0, 1)) for e in chosen)
        favorable_still_harmed += int(n > 0 and favorable/len(path) > EPS)
        seeded = tuple(1 if rng.getrandbits(1) else -1 for _ in chosen)
        shuffled = sorted(clock.sample(available, n), key=lambda e: e.time)
        swapped += int(shuffled != chosen)
        changed += len(set(shuffled)-set(chosen))
        reassigned += sum(a != b for a, b in zip(shuffled, chosen, strict=True))
        # Transport signed doses in their original order, not the sign the
        # model would have chosen at each destination.
        designs = {
            "first_stop": ([], [()]),
            "capped_repair": (chosen, [original]),
            "opposite": (chosen, [tuple(-d for d in original)]),
            "seeded_sign": (chosen, [seeded]),
            "fair_expectation": (chosen, product((-1, 1), repeat=n)),
            "shuffled_time": (shuffled, [original]),
        }
        for name, (slots, vectors) in designs.items():
            cases = [_evaluate(start, len(path), slots, signs) for signs in vectors]
            buckets[name].append(cases)
            if name == "fair_expectation":
                # Know every outcome in advance but keep the original schedule.
                best_any.append([min(c["gap"] for c in cases)])
                best_valid.append([min(c["gap"] for c in cases if not c["invalid_steps"])])
    if not histogram:
        raise ValueError("no selected PISA recipients")
    people = sum(histogram.values())
    arms = {name: _summarize(buckets[name], 0 if name == "first_stop" else total)
            for name in names}
    return dict(
        status="PARTIAL", release="BLOCKED", people=people,
        registered=registered, recoveries_by_person=dict(sorted(histogram.items())),
        recipients=people-histogram["0"], cap=CAP,
        first_fee=people*m.FEE, first_dose=people*m.INITIAL,
        seeds=dict(direction=SEED_SIGN, timing=SEED_TIME),
        timing=dict(movable_people=movable, moved_people=swapped,
                    new_slots=changed, shifted_doses=reassigned),
        lower_bounds=dict(
            initially_harmed_without_slot=no_slot,
            recipients_still_harmed_even_if_every_original_dose_helped=favorable_still_harmed,
            oracle_unconstrained_harmed=sum(x[0] > EPS for x in best_any),
            oracle_unconstrained_tail=_tails(best_any)[0],
            oracle_valid_harmed=sum(x[0] > EPS for x in best_valid),
            oracle_valid_tail=_tails(best_valid)[0],
            scope="Hindsight choice of direction only at every frozen admission. "
                  "Valid requires a positive pre-repair gap and sufficient signed "
                  "reserve at each repair. Optimistic per-dose label bound freezes "
                  "later predictions even when the earlier response is changed."),
        arms=arms,
        scope="R61 PISA selected recipients, original row order. Post hoc, frozen "
              "proposals and future-dependent admissions. Controls can violate the "
              "repair cap. Shuffled time uses only registered slots, preserving the "
              "person's ordered signed doses and fees. First stop pays no recoveries. "
              "Synthetic fees only. No independent holdout or runtime certification.",
        metrics="Per-person mean charged Brier vs base. Positive mean gain is better. "
                "Tail is the upper 5% fractional mean of person gaps. Fair uses "
                "independent equiprobable sign vectors per person, with expectations "
                "of harm counts, empirical tail and maximum, not risks of mean gaps. "
                "Breach counts concern recovery steps only. Invalid includes acting "
                "when no repair is needed or when worst-case reserve exceeds cap.")


def report(rows, model):
    """Original R61 test rows and model. Never emit person keys or trajectories."""
    if any(row[3] != "test" for row in rows):
        raise ValueError("test panel required")
    mem, selected = m.index(rows, model["scale"]), m.roster(rows)
    paths = (list(m.walk(m.contexts(row, model, mem), m.labels(row, model["scale"]),
                         model, True))
             for row in rows if row[0] != "J" and row[2] in selected)
    return _audit(paths)
