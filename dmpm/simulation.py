"""Parameter-recovery controls, separate from the multi-event cue example.

Each trial has one signed event and a delay. Baselines select a single
half-life. Partial pooling learns population masses over the same grid.
Only development and calibration histories contribute to fitting.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import astuple, dataclass
from functools import lru_cache
from itertools import islice, pairwise
from math import exp, fsum, isfinite, log
from operator import mul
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

# Bits (left to right): continuous scale, hyperbolic kernel, 10% response flips.
FACTORIAL = tuple(f"{i:03b}" for i in range(8))
# Match the continuous distribution's first two moments on the log2 scale.
SCALE_CONTROLS = ("grid_matched", "narrow_pair")
DRAWS_PER_SEED = DEVELOPMENT * (1 + 3 * HISTORY) + EVALUATION * (1 + 3 * (HISTORY + HOLDOUT))
EM_TOL = 1e-10
EM_MAX_ITER = 1000
_PERIOD = 1 << 32
_STEP = 0x6D2B79F5
_PHASE = pow(_STEP, -1, _PERIOD)


def overlap(seeds: Iterable[int], draws: int) -> bool:
    """Do any equal-length Mulberry32 streams share a generator state?

    Pass each intended stream once, including raw per-person seed offsets.
    Offsets wrap modulo 2**32. Disjoint segments can still be dependent.
    """
    if type(draws) is not int or not 1 <= draws <= _PERIOD:
        raise ValueError("draws must be an integer in [1, 2**32]")
    capacity = _PERIOD // draws
    starts = []
    for seed in seeds:
        if type(seed) is not int:
            raise ValueError("stream seeds must be integers")
        if len(starts) >= capacity:
            return True
        # Multiplication by the inverse step maps each state advance to +1.
        starts.append((seed * _PHASE + 1) % _PERIOD)
    if len(starts) < 2:
        return False
    starts.sort()
    return (starts[0] + _PERIOD - starts[-1] < draws
            or any(b - a < draws for a, b in pairwise(starts)))


def _uniform(seed: int) -> Iterator[float]:
    """Mulberry32, with explicit 32-bit wraparound for browser parity."""
    mask = _PERIOD - 1
    step = _STEP
    while True:
        seed = (seed + step) & mask
        a = ((seed ^ (seed >> 15)) * (seed | 1)) & mask
        a ^= (a + ((a ^ (a >> 7)) * (a | 61))) & mask
        yield (a ^ (a >> 14)) / 2**32


class Trial(NamedTuple):
    sign: int
    lag: float
    response: int


def _probability(h: float, sign: int, lag: float) -> float:
    if not isfinite(lag) or lag < 0:
        raise ValueError("lag must be finite and nonnegative")
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or 1")
    # The sentinel zero is a candidate with no memory signal.
    return 0.5 if h == 0 else sigmoid(3 * sign * 2 ** (-lag / h))


# Precompute the sampled lags. Hand-built trials may use other finite delays.
_PROBS = {
    (h, sign, lag): _probability(h, sign, lag)
    for h in GRID
    for sign in (-1, 1)
    for lag in LAGS
}


# Cache log probabilities once, keeping the original trial summation order.
_LOG_P = {
    h: {
        Trial(s, t, y): log(_PROBS[h, s, t] if y else 1 - _PROBS[h, s, t])
        for s in (-1, 1) for t in LAGS for y in (0, 1)
    }
    for h in GRID
}


# The sampler uses 20 immutable trials. A person's history and test reuse the
# same response table, even when h is drawn from a continuous distribution.
_OUTCOMES = {(s, t): (Trial(s, t, 0), Trial(s, t, 1)) for s in (-1, 1) for t in LAGS}


class _Law(NamedTuple):
    hyperbolic: bool
    flip: bool


@lru_cache(maxsize=32)
def _responses(h: float, law: _Law):
    table = {}
    for (s, t), outcomes in _OUTCOMES.items():
        p = sigmoid(3 * s / (1 + t / h)) if law.hyperbolic else _probability(h, s, t)
        # Marginalizing the flip preserves one shared response draw per trial.
        table[s, t] = (0.1 + 0.8 * p if law.flip else p, outcomes)
    return table


def _trials(rng: Iterator[float], h: float, n: int, mismatch: bool | _Law) -> tuple[Trial, ...]:
    # The original boolean switches both effects together. The factorial separates them.
    law = _Law(mismatch, mismatch) if isinstance(mismatch, bool) else mismatch
    table = _responses(h, law)
    rows = []
    for _ in range(n):
        lag = LAGS[int(next(rng) * len(LAGS))]
        sign = -1 if next(rng) < 0.5 else 1
        p, outcomes = table[sign, lag]
        rows.append(outcomes[next(rng) < p])
    return tuple(rows)


def _log_likelihood(h: float, trials: Sequence[Trial]) -> float:
    table = _LOG_P[h]
    total = 0.0
    for trial in trials:
        try:
            total += table[trial]
        except KeyError:
            s, t, y = trial
            if y not in (0, 1):
                raise ValueError("response must be 0 or 1") from None
            p = _probability(h, s, t)
            total += log(p if y else 1 - p)
    return total


def _loss(h: float, trials: Sequence[Trial]) -> float:
    """Mean natural-log loss. All candidate logits lie in [-3, 3]."""
    return -_log_likelihood(h, trials) / len(trials)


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


@dataclass(frozen=True, slots=True)
class DetailedResult(Result):
    """One seed. Prior and both axes of the optional count matrix use GRID order."""

    all_other_loss: float
    all_other_penalty: float
    pooled_loss: float
    pooled_gain: float
    prior: tuple[float, ...]
    em_iterations: int
    confusion: tuple[tuple[int, ...], ...] | None
    prior_loss: float
    update_gain: float


def _all_other_loss(fitted: Sequence[float], held_out: Sequence[Sequence[Trial]]) -> float:
    """Average over all other people, including those with the same fitted h."""
    n = len(fitted)
    if n < 2 or len(held_out) != n or any(not rows for rows in held_out):
        raise ValueError("need a test set per person and at least two people")
    counts = Counter(fitted)
    return fsum(
        fsum((count - (h == own)) * _loss(h, rows) for h, count in counts.items()) / (n - 1)
        for own, rows in zip(fitted, held_out)
    ) / n


def _likelihoods(history: Sequence[Trial]) -> tuple[float, ...]:
    """Center each person's total log likelihood at its maximum before exponentiating."""
    if not history:
        raise ValueError("need a nonempty history")
    scores = [_log_likelihood(h, history) for h in GRID]
    peak = max(scores)
    return tuple(exp(score - peak) for score in scores)


def _posterior(prior: Sequence[float], likelihoods: Sequence[float]) -> list[float]:
    # Subtracting the peak in _likelihoods guarantees at least one term is 1.
    # All prior masses stay positive under the Dirichlet(2) MAP update.
    weights = list(map(mul, prior, likelihoods))
    total = fsum(weights)
    return [w / total for w in weights]


def _fit_prior(
    development: Sequence[Sequence[Trial]], *, max_iter: int = EM_MAX_ITER
) -> tuple[tuple[float, ...], int]:
    """Estimate population masses by MAP-EM using development people only."""
    if not development:
        raise ValueError("need development histories")
    likelihoods = [_likelihoods(history) for history in development]
    k = len(GRID)
    prior = (1 / k,) * k
    for iteration in range(1, max_iter + 1):
        totals = [1.0] * k  # alpha - 1 per cell, one responsibility vector per person
        for row in likelihoods:
            for j, mass in enumerate(_posterior(prior, row)):
                totals[j] += mass
        updated = tuple(total / (len(development) + k) for total in totals)
        if max(abs(a - b) for a, b in zip(prior, updated)) <= EM_TOL:
            return updated, iteration
        prior = updated
    raise RuntimeError(f"MAP-EM did not converge in {max_iter} iterations")


def _mixture_scorer(weights: Sequence[float]) -> Callable[[Sequence[Trial]], float]:
    """Freeze a mixture of probabilities before looking at any holdout responses."""
    probs = {
        (s, t): fsum(w * _PROBS[h, s, t] for h, w in zip(GRID, weights))
        for s in (-1, 1) for t in LAGS
    }

    def score(rows: Sequence[Trial]) -> float:
        total = 0.0
        for s, t, y in rows:
            try:
                p = probs[s, t]
            except KeyError:
                p = fsum(w * _probability(h, s, t) for h, w in zip(GRID, weights))
                probs[s, t] = p
            total -= log(p if y else 1 - p)
        return total / len(rows)

    return score


def _pooled_loss(posterior: Sequence[float], rows: Sequence[Trial]) -> float:
    return _mixture_scorer(posterior)(rows)


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or not 1 <= seed <= 2**31 - 1:
        raise ValueError("seed must be an integer in [1, 2147483647]")


def _sample(world: str, rng: Iterator[float]):
    """Draw one scale per person and (lag, sign, response) per trial, in that order."""
    code = world if world in FACTORIAL else ("111" if world == "mismatch" else "000")
    law = _Law(code[1] == "1", code[2] == "1")

    def true_scale() -> float:
        u = next(rng)  # Also consumed in the two fixed-scale worlds.
        if world == "null":
            return 0.0
        if world == "shared":
            return 3.0
        if world == "grid_matched":
            return (1.5, 3., 3., 3., 6., 6., 6., 12.)[int(8 * u)]
        if world == "narrow_pair":
            return 1.5 * 2 ** (1.5 + (-1 if u < .5 else 1) * .75**.5)
        if code[0] == "1":
            return 1.5 * 8**u
        return 1.5 if u < 0.5 else 12.0

    development = [_trials(rng, true_scale(), HISTORY, law) for _ in range(DEVELOPMENT)]
    truth, histories, held_out = [], [], []
    for _ in range(EVALUATION):
        h = true_scale()
        truth.append(h)
        histories.append(_trials(rng, h, HISTORY, law))
        held_out.append(_trials(rng, h, HOLDOUT, law))
    return development, truth, histories, held_out


def _fit_baselines(
    development: Sequence[Sequence[Trial]], histories: Sequence[Sequence[Trial]]
) -> tuple[float, list[float]]:
    common = _fit([trial for rows in development for trial in rows])
    return common, [_fit(rows) for rows in histories]


def experiment(world: str, seed: int = DEFAULT_SEED) -> Result:
    """Run the original four-world study, preserving its five-field result."""
    if world not in WORLDS:
        raise ValueError(f"unknown world: {world}")
    _validate_seed(seed)
    development, _, histories, held_out = _sample(world, _uniform(seed))
    common, fitted = _fit_baselines(development, histories)
    return _score(common, fitted, held_out)


def _analyze(world: str, rng: Iterator[float]) -> DetailedResult:
    development, truth, histories, held_out = _sample(world, rng)
    common, fitted = _fit_baselines(development, histories)
    prior, iterations = _fit_prior(development)
    posteriors = [_posterior(prior, _likelihoods(history)) for history in histories]

    base = _score(common, fitted, held_out)
    other = _all_other_loss(fitted, held_out)
    pooled = fsum(_pooled_loss(p, rows) for p, rows in zip(posteriors, held_out)) / len(fitted)
    # Freeze the same development mixture for everyone to isolate the history update.
    prior_loss = fsum(map(_mixture_scorer(prior), held_out)) / len(held_out)
    confusion = None
    if world in ("null", "shared", "individual", "000", "grid_matched"):
        counts = [[0] * len(GRID) for _ in GRID]
        for h, estimate in zip(truth, fitted):
            counts[GRID.index(h)][GRID.index(estimate)] += 1
        confusion = tuple(map(tuple, counts))
    return DetailedResult(
        *astuple(base),
        all_other_loss=other, all_other_penalty=other - base.personal_loss,
        pooled_loss=pooled, pooled_gain=base.common_loss - pooled,
        prior=prior, em_iterations=iterations, confusion=confusion,
        prior_loss=prior_loss, update_gain=prior_loss - pooled,
    )


def analyze(world: str, seed: int = DEFAULT_SEED) -> DetailedResult:
    """Analyze an original world, three-bit condition or matched scale control."""
    if world not in WORLDS + FACTORIAL + SCALE_CONTROLS:
        raise ValueError(f"unknown world: {world}")
    _validate_seed(seed)
    return _analyze(world, _uniform(seed))


def analyze_seed(seed: int = DEFAULT_SEED) -> dict[str, DetailedResult]:
    """Reuse one draw stream across the worlds, factorial and scale controls."""
    _validate_seed(seed)
    draws = tuple(islice(_uniform(seed), DRAWS_PER_SEED))
    results = {name: _analyze(name, iter(draws)) for name in WORLDS}
    aliases = {"000": "individual", "111": "mismatch"}
    for code in FACTORIAL:
        results[code] = results[aliases[code]] if code in aliases else _analyze(code, iter(draws))
    for name in SCALE_CONTROLS:
        results[name] = _analyze(name, iter(draws))
    return results
