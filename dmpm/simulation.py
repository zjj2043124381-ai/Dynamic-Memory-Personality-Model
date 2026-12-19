"""Parameter-recovery controls, separate from the multi-event cue example.

Each trial has one signed event and a delay. The fitted half-life is the
only free parameter. Selection never consumes a held-out response.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import log
from typing import NamedTuple

from .memory import sigmoid

GRID = (0.0, 1.5, 3.0, 6.0, 12.0)
LAGS = (1, 2, 4, 8, 16)
WORLDS = ("null", "shared", "individual", "mismatch")
DEVELOPMENT = 64
EVALUATION = 128
HISTORY = 24
HOLDOUT = 48
DEFAULT_SEED = 20261219


def _uniform(seed: int) -> Iterator[float]:
    """Mulberry32, with explicit 32-bit wraparound for browser parity."""
    mask = 0xFFFFFFFF
    while True:
        seed = (seed + 0x6D2B79F5) & mask
        a = ((seed ^ (seed >> 15)) * (seed | 1)) & mask
        a ^= (a + ((a ^ (a >> 7)) * (a | 61))) & mask
        yield (a ^ (a >> 14)) / 2**32


class Trial(NamedTuple):
    sign: int
    lag: int
    response: int


def _probability(h: float, sign: int, lag: int) -> float:
    # The sentinel zero is a candidate with no memory signal.
    return 0.5 if h == 0 else sigmoid(3 * sign * 2 ** (-lag / h))


# All fitted candidates use the same finite set of predictors.
_PROBS = {
    (h, sign, lag): _probability(h, sign, lag)
    for h in GRID
    for sign in (-1, 1)
    for lag in LAGS
}


def _trials(rng: Iterator[float], h: float, n: int, mismatch: bool) -> tuple[Trial, ...]:
    rows = []
    for _ in range(n):
        lag = LAGS[int(next(rng) * len(LAGS))]
        sign = -1 if next(rng) < 0.5 else 1
        if mismatch:
            # Hyperbolic decay with a 10% symmetric response flip rate.
            p = 0.1 + 0.8 * sigmoid(3 * sign / (1 + lag / h))
        else:
            p = _PROBS[h, sign, lag]
        rows.append(Trial(sign, lag, int(next(rng) < p)))
    return tuple(rows)


def _loss(h: float, trials: Sequence[Trial]) -> float:
    """Mean natural-log loss. All candidate logits lie in [-3, 3]."""
    total = 0.0
    for sign, lag, response in trials:
        p = _PROBS[h, sign, lag]
        total -= log(p if response else 1 - p)
    return total / len(trials)


def _fit(history: Sequence[Trial]) -> float:
    # Stable minimum resolves exact ties by the published grid order.
    return min(GRID, key=lambda h: _loss(h, history))


@dataclass(frozen=True, slots=True)
class Result:
    common_loss: float
    personal_loss: float
    swapped_loss: float
    gain: float
    swap_penalty: float


def _score(
    common: float,
    fitted: Sequence[float],
    held_out: Sequence[Sequence[Trial]],
) -> Result:
    """Rotate fitted parameters by one person while keeping outcomes fixed."""
    n = len(fitted)
    if n < 2 or len(held_out) != n or any(not rows for rows in held_out):
        raise ValueError("need a test set per person and at least two people")
    shared = personal = swapped = 0.0
    for i, rows in enumerate(held_out):
        shared += _loss(common, rows)
        personal += _loss(fitted[i], rows)
        swapped += _loss(fitted[(i + 1) % n], rows)
    return Result(
        shared / n,
        personal / n,
        swapped / n,
        (shared - personal) / n,
        (swapped - personal) / n,
    )


def experiment(world: str, seed: int = DEFAULT_SEED) -> Result:
    """Run a fixed development/calibration/holdout design on synthetic data."""
    if world not in WORLDS:
        raise ValueError(f"unknown world: {world}")
    if type(seed) is not int or not 1 <= seed <= 2**31 - 1:
        raise ValueError("seed must be an integer in [1, 2147483647]")
    rng = _uniform(seed)
    mismatch = world == "mismatch"

    def true_scale() -> float:
        # Keep the draw schedule identical across worlds.
        u = next(rng)
        if world == "null":
            return 0.0
        if world == "shared":
            return 3.0
        if mismatch:
            return 1.5 * 8**u
        return 1.5 if u < 0.5 else 12.0

    development = []
    for _ in range(DEVELOPMENT):
        development.extend(_trials(rng, true_scale(), HISTORY, mismatch))
    common = _fit(development)

    fitted, held_out = [], []
    for _ in range(EVALUATION):
        scale = true_scale()
        fitted.append(_fit(_trials(rng, scale, HISTORY, mismatch)))
        held_out.append(_trials(rng, scale, HOLDOUT, mismatch))
    return _score(common, fitted, held_out)
