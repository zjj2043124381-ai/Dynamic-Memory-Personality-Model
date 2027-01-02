"""R56 synthetic timing diagnostic. No human data or measured cost claims.

One signed correction per block of three, forced at its deadline if needed.
The never-veto strategy therefore spends at the first slot. Early veto treats
absence of evidence as failure. Staged veto waits for two written outcomes.
These are matched timing controls, not deployable versions of the risk gate.
"""

from heapq import heappop, heappush
from math import fsum
from random import Random
from statistics import fmean
from typing import NamedTuple

SEED = 560803
ARMS = ("staged", "early", "never", "random")
REGIMES = ("stable", "pulse", "reversal")
BLOCK = 3
STEPS = 24
DOSE = 0.004
PROBE = 0.000005
MOVE = 0.000025


class Event(NamedTuple):
    at: int
    feedback: int
    write: int
    aligned: bool
    probability: float


def path(person, regime, delayed):
    """Binary proposal alignment. Common innovation, onset and delays across arms."""
    if regime not in REGIMES:
        raise ValueError("unknown regime")
    rng = Random(SEED + person)
    onset = rng.randrange(7, 14)
    stop = {"stable": onset, "pulse": onset + 2, "reversal": STEPS}[regime]
    for t in range(STEPS):
        p = .20 if onset <= t < stop else .80
        aligned = rng.random() < p
        # Exogenous irregular delays, independent of sign and observed reward.
        lag = rng.choice((0, 0, 2, 4))
        extra = rng.randrange(3)
        f = t + (lag if delayed else 0)
        yield Event(t, f, f + (extra if delayed else 0), aligned, p)


def value(aligned):
    """Gain vs .5, excluding the common probe charge. Works for probabilities."""
    return DOSE * (2 * aligned - 1 - DOSE) - MOVE


def schedule(events, person, arm):
    """Only strictly earlier writes can alter a decision. Ties use event order."""
    if arm not in ARMS or len(events) != STEPS:
        raise ValueError("invalid arm or horizon")
    queue = []
    rng = Random(SEED + 1_000_000 + person)
    fast = slow = 0.
    n = 0
    selected = []
    forced = 0
    for t, event in enumerate(events):
        if event.at != t or not t <= event.feedback <= event.write:
            raise ValueError("invalid event clock")
        while queue and queue[0][0] < t:
            _, _, reward = heappop(queue)
            fast += .55 * (reward - fast)
            slow += .09 * (reward - slow)
            n += 1
        if t % BLOCK == 0:
            spent = False
            target = t + rng.randrange(BLOCK)
        if not spent:
            permit = {
                "never": True,
                "early": .35 * fast + .65 * slow > 0,
                "staged": n < 2 or .35 * fast + .65 * slow > 0,
                "random": t == target,
            }[arm]
            if permit or t % BLOCK == BLOCK - 1:
                selected.append(t)
                forced += not permit
                spent = True
        # Full shadow feedback for every candidate, including vetoed proposals.
        heappush(queue, (event.write, t, value(event.aligned)))
    return tuple(selected), forced


def score(events, selected):
    if tuple(t // BLOCK for t in selected) != tuple(range(STEPS // BLOCK)):
        raise ValueError("unmatched slots")
    actual = [value(events[t].aligned) for t in selected]
    expected = [value(events[t].probability) for t in selected]
    return tuple(fsum(gains) / STEPS - PROBE for gains in (actual, expected))


def report(people=512):
    if type(people) is not int or people < 1:
        raise ValueError("positive person count required")
    result = {}
    for regime in REGIMES:
        for delayed in (False, True):
            groups = {arm: [] for arm in ARMS}
            for person in range(people):
                events = tuple(path(person, regime, delayed))
                for arm in ARMS:
                    selected, forced = schedule(events, person, arm)
                    groups[arm].append((*score(events, selected), forced))
            metrics = {}
            for arm, rows in groups.items():
                metrics[arm] = {
                    "gain_micro": round(fmean(x[0] for x in rows) * 1e6, 6),
                    "latent_gain_micro": round(fmean(x[1] for x in rows) * 1e6, 6),
                    "harmed_vs_center": sum(x[0] < 0 for x in rows),
                    "forced": sum(x[2] for x in rows),
                    "staged_better_tie_worse": [
                        sum((a[0] > b[0]) - (a[0] < b[0]) == sign
                            for a, b in zip(groups["staged"], rows, strict=True))
                        for sign in (1, 0, -1)
                    ],
                }
            result[regime + ("_late" if delayed else "_prompt")] = metrics
    return {"seed": SEED, "people": people, "steps": STEPS,
            "doses_each": STEPS // BLOCK, "signed_step_magnitude": DOSE,
            "total_fee_each": MOVE * (STEPS // BLOCK) + PROBE * STEPS,
            "unit": "micro-Brier gain per forecast vs free center",
            "scope": "synthetic paired timing only", "cells": result}


if __name__ == "__main__":
    import json
    print(json.dumps(report(), sort_keys=True, indent=2))
