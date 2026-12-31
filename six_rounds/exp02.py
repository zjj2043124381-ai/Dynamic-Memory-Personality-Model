"""Paired synthetic loss under a common eight-read schedule."""

import json
import random
from itertools import islice
from math import ceil, fsum
from statistics import fmean
from typing import NamedTuple


SEED, N, CAL, T, BUDGET = 20270105, 180, 20, 80, 8
SLOTS = tuple(range(0, T, T // BUDGET))
GRID = tuple((gate / 1000, stop / 1000)
             for gate in range(-10, 41, 2) for stop in (0, 4, 8, 16, 32))
REPS = 500


class Person(NamedTuple):
    calibration: float
    baseline: float
    gains: tuple
    feedback: tuple


def cohort(split, generator, n=N):
    """C reverses after calibration. D adds large feedback noise."""
    mu, sd, reliability, spread, shift, scale = {
        "A": (0, .9, .72, .12, .45, 1),
        "B": (.25, 1.15, .62, .16, .58, 1.15),
        "C": (-.2, .65, .80, .08, .30, .85),
        "D": (-.2, .65, .80, .08, .30, 1.25),
    }[generator]
    people = {}
    for i in range(n):
        pid = f"{split}-{generator}-{i}"
        rng = random.Random(f"{SEED}-{pid}")
        trait = rng.gauss(mu, sd)
        r = min(.98, max(.15, rng.gauss(reliability, spread)))
        change = rng.randint(28, 60) if rng.random() < shift else CAL + T
        cal = fmean(scale * (.01 + .018 * trait) + rng.gauss(0, .012 / r)
                    for _ in range(CAL))
        base = fmean(rng.gauss(.5, .01) for _ in range(T))
        gains, feedback = [], []
        for t in SLOTS:
            effect = (-trait if generator == "C" else trait) - .8 * (CAL + t >= change)
            gains.append(rng.gauss(.016 * effect, .004 / r))
            # Only the noisy proxy for a completed read is observable.
            feedback.append(rng.gauss(.016 * effect, (.04 if generator == "D" else .008) / r))
        people[pid] = Person(cal, base, tuple(gains), tuple(feedback))
    return people


def reads(calibration, feedback, gate, stop):
    if gate is not None and calibration <= gate:
        return 0
    if stop is not None:
        for count, signal in enumerate(islice(feedback, BUDGET), 1):
            if signal < -stop:
                return count
    return BUDGET


def score(people, gate=None, stop=None):
    rows = {}
    for pid, p in people.items():
        count = reads(p.calibration, p.feedback, gate, stop)
        rows[pid] = (p.baseline - fsum(p.gains[:count]) / T, count)
    return rows


def worst10(losses):
    """Average of the largest ceil(n / 10) participant losses."""
    return fmean(sorted(losses, reverse=True)[:(len(losses) + 9) // 10])


def fit(train):
    def objective(policy):
        losses = [loss for loss, _ in score(train, *policy).values()]
        return worst10(losses) + .1 * fmean(losses)
    return min(GRID, key=objective)


def summarize(rows, baseline):
    if rows.keys() != baseline.keys():
        raise ValueError("Unpaired participants")
    losses, counts = zip(*rows.values())
    gains = [baseline[pid][0] - row[0] for pid, row in rows.items()]
    served = sum(c > 0 for c in counts)
    return dict(mean_loss=fmean(losses), worst10_mean_loss=worst10(losses),
                mean_gain_vs_no_memory=fmean(gains),
                helped=sum(x > 0 for x in gains), harmed=sum(x < 0 for x in gains),
                served=served, service_coverage=served / len(counts),
                opportunity_coverage=fmean(counts) / BUDGET, mean_reads=fmean(counts))


def paired(rows, reference, seed):
    """Pair by ID before computing upper-tail excess loss or resampling."""
    if rows.keys() != reference.keys():
        raise ValueError("Unpaired participants")
    delta = [rows[pid][0] - reference[pid][0] for pid in sorted(rows)]
    rng = random.Random(seed)
    means = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(REPS))
    return dict(mean=fmean(delta), worst10_mean=worst10(delta),
                mean_ci95=[means[ceil(q * REPS) - 1] for q in (.025, .975)],
                harmed=sum(x > 0 for x in delta))


def evaluate(people, policy, seed):
    arms = dict(no_memory={key: (p.baseline, 0) for key, p in people.items()},
                full_read=score(people), static_gate=score(people, policy[0]),
                dynamic=score(people, *policy))
    return dict(arms={a: summarize(rows, arms["no_memory"]) for a, rows in arms.items()},
                dynamic_minus={a: paired(arms["dynamic"], rows, seed)
                               for a, rows in arms.items() if a != "dynamic"})


def run():
    train = cohort("train", "A")
    policy = fit(train)
    seen, results = set(train), {}
    for g in "ABCD":
        test = cohort("test", g)
        if seen.intersection(test):
            raise ValueError("Repeated participant")
        seen.update(test)
        results[g] = evaluate(test, policy, f"bootstrap-{SEED}-{g}")
    return dict(status="PARTIAL", synthetic_only=True, seed=SEED,
                train_A=len(train), test_per_generator=N, unseen_generators=["B", "C", "D"],
                calibration_steps=CAL, evaluation_steps=T, read_budget=BUDGET, read_slots=list(SLOTS),
                gate=policy[0], stop_below=-policy[1],
                objective="upper 10% mean loss + 0.1 * mean loss",
                bootstrap_person_reps=REPS, results=results)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
