"""Synthetic transfer of observed history across tasks and sources.

The short-term observations are identical for a stable latent effect and a
temporary state. Their difference exists only after the simulated reset.
"""

import math
import random
import statistics
from typing import NamedTuple


SEED = 20270106
N = 320
HISTORY = 16
FUTURE = 24


class Event(NamedTuple):
    time: int
    cue: int
    y: int


def block(rng, start, count, effect, shift):
    """Each task/source block has a new intercept and observed binary cue."""
    rows = []
    for t in range(start, start + count):
        cue = rng.randrange(2)
        p = 0.39 + 0.22 * cue + 0.21 * effect + shift
        rows.append(Event(t, cue, int(rng.random() < p)))
    return rows


def sign(rng):
    return rng.choice((-1, 1))


def fit_prior():
    """Separate people observed before any evaluation histories."""
    rng = random.Random(SEED)
    counts, successes = [2, 2], [1, 1]
    for _ in range(N):
        for row in block(rng, -HISTORY, HISTORY, sign(rng), 0):
            counts[row.cue] += 1
            successes[row.cue] += row.y
    return [a / b for a, b in zip(successes, counts)]


def offset(history, prior, cutoff=HISTORY):
    """Frozen residual correction with four zero-residual pseudo-observations."""
    if any(r.time >= cutoff for r in history):
        raise ValueError("history must strictly precede the prediction cutoff")
    return sum(r.y - prior[r.cue] for r in history) / (len(history) + 4)


def loss(rows, prior, adjustment):
    probs = [max(0.01, min(0.99, p + adjustment)) for p in prior]
    return -sum(math.log(probs[r.cue] if r.y else 1 - probs[r.cue])
                for r in rows) / len(rows)


def paired(a, b):
    """Pointwise normal interval across independent target-donor groups."""
    if len(a) != len(b):
        raise ValueError("unpaired losses")
    diffs = [x - y for x, y in zip(a, b)]
    mean = statistics.fmean(diffs)
    radius = 1.96 * statistics.stdev(diffs) / math.sqrt(len(diffs))
    return [round(x, 6) for x in (mean, mean - radius, mean + radius)]


def summarize(records):
    scores = {key: [r[key] for r in records] for key in records[0]}
    return {
        "log_loss": {k: round(statistics.fmean(v), 6) for k, v in scores.items()},
        "gain_vs_no_history": {
            k: paired(scores["none"], v) for k, v in scores.items() if k != "none"
        },
        "own_gain_vs_wrong_history": {
            k: paired(scores[k], scores["own"]) for k in ("mismatch", "cross_sample")
        },
    }


def run():
    prior = fit_prior()
    sample = random.Random(SEED + 1)
    external = random.Random(SEED + 2)
    transfer, reset, stable_late, temporary_late = [], [], [], []
    for _ in range(N):
        # One fresh same-cohort donor and one independent cohort's same row
        # index per target. No donor is reused or also scored as a target.
        initial, renewed = sign(sample), sign(sample)
        past = block(sample, 0, HISTORY, initial, 0)
        wrong = block(sample, 0, HISTORY, sign(sample), 0)
        other = block(external, 0, HISTORY, sign(external), 0)
        frozen = {
            "none": offset([], prior),
            "own": offset(past, prior),
            "mismatch": offset(wrong, prior),
            "cross_sample": offset(other, prior),
        }
        prefixes = {f"own_{k}": offset(past[:k], prior) for k in (4, 8)}
        # Couple counterfactuals on the same cues and response uniforms.
        for start, shift, retained, redrawn, extra in (
            (HISTORY, 0.04, transfer, reset, prefixes),
            (HISTORY + FUTURE, -0.05, stable_late, temporary_late, {}),
        ):
            seed = sample.getrandbits(64)
            for effect, records, adjustments in (
                (initial, retained, {**frozen, **extra}), (renewed, redrawn, frozen)
            ):
                rows = block(random.Random(seed), start, FUTURE, effect, shift)
                records.append({k: loss(rows, prior, v) for k, v in adjustments.items()})
    return {
        "status": "PARTIAL",
        "seed": SEED,
        "design": {
            "fit_people": N, "target_people": N, "unique_donors_per_control": N,
            "task_source_intervals": {
                "A": [0, HISTORY - 1], "B": [HISTORY, HISTORY + FUTURE - 1],
                "C": [HISTORY + FUTURE, HISTORY + 2 * FUTURE - 1],
            },
            "history": "A only, frozen before B even when predicting C",
            "gain": "comparator minus model log loss in nats per event",
            "interval": "[mean, low, high], paired person-level 95% normal CI conditional on frozen fit",
        },
        "B_stable_or_temporary": summarize(transfer),
        "B_reset_before_transfer": summarize(reset),
        "C_stable": summarize(stable_late),
        "C_temporary_reset_after_B": summarize(temporary_late),
        "C_own_gain_stable_minus_temporary": paired(
            [r["none"] - r["own"] for r in stable_late],
            [r["none"] - r["own"] for r in temporary_late],
        ),
        "persistent_personality": "Unidentified. Identical A and B under both mechanisms. "
                                  "C tests the imposed synthetic reset only.",
    }
