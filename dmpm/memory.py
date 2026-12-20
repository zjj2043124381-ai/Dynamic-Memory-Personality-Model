"""Time-dependent memory weights for one frozen prediction.

Days are measured on a single, arbitrary time axis. A positive event supports
the target action (ask for a hint), a negative one supports trying alone.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import exp, fsum, isfinite, ldexp


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        if isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{name} must be a finite number")


def _unit(value: float, name: str) -> float:
    if not 0 <= _finite(value, name) <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")
    return value


def decay(initial: float, days: float, half_life: float) -> float:
    """Return the remaining weight after a nonnegative elapsed time."""
    if _finite(initial, "initial") < 0 or _finite(days, "days") < 0:
        raise ValueError("initial weight and elapsed time must be nonnegative")
    if _finite(half_life, "half_life") <= 0:
        raise ValueError("half_life must be positive")
    # Split very long delays so a large initial weight can still survive.
    elapsed = float(days) / float(half_life)
    if elapsed > 2100:  # Even the largest finite float rounds to zero.
        return 0.0
    whole = int(elapsed)
    return ldexp(initial * 2.0 ** (whole - elapsed), -whole)


def sigmoid(x: float) -> float:
    """Avoid overflow in the tails."""
    z = exp(-abs(x))
    return 1 / (1 + z) if x >= 0 else z / (1 + z)


@dataclass(frozen=True, slots=True)
class Memory:
    key: str
    day: float
    value: float
    slow_share: float
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("every memory needs a nonempty key")
        _finite(self.day, "day")
        if not -1 <= _finite(self.value, "value") <= 1:
            raise ValueError("value must lie in [-1, 1]")
        _unit(self.slow_share, "slow_share")
        _unit(self.confidence, "confidence")


@dataclass(frozen=True, slots=True)
class Prediction:
    weights: tuple[tuple[str, float], ...]
    evidence: float
    probability: float


def predict(
    history: Iterable[Memory],
    day: float,
    *,
    fast_days: float = 2.0,
    slow_days: float = 45.0,
    matches: Mapping[str, float] | None = None,
    cue: str | None = None,
    multiplier: float = 1.0,
    baseline: float = 0.0,
    gain: float = 3.6,
) -> Prediction:
    """Read a snapshot without writing outcomes back to it.

    baseline includes any precomputed context effect on the logit scale.
    A missing match defaults to 1. The cue affects at most one event.
    """
    day = _finite(day, "day")
    _finite(baseline, "baseline")
    _finite(gain, "gain")
    if not 0 < _finite(fast_days, "fast_days") < _finite(slow_days, "slow_days"):
        raise ValueError("require 0 < fast_days < slow_days")
    if _finite(multiplier, "multiplier") <= 0:
        raise ValueError("multiplier must be positive")
    if multiplier != 1 and cue is None:
        raise ValueError("a non-neutral multiplier needs a cue")

    if matches is not None and not isinstance(matches, Mapping):
        raise ValueError("matches must be a mapping from event keys to scores")
    if cue is not None and not isinstance(cue, str):
        raise ValueError("cue must be an event key")
    match = {} if matches is None else matches
    weights: dict[str, float] = {}
    signed = []
    for event in history:
        if not isinstance(event, Memory):
            raise ValueError("history must contain Memory events")
        if event.key in weights:
            raise ValueError(f"duplicate memory key: {event.key}")
        elapsed = day - event.day
        if elapsed < 0:
            raise ValueError(f"future memory: {event.key}")
        # Apply the only factor that may exceed one before the unit factors.
        q = float(multiplier) if cue == event.key else 1.0
        q *= event.confidence
        q *= _unit(match.get(event.key, 1.0), "match")
        fast = decay(q * (1 - event.slow_share), elapsed, fast_days)
        slow = decay(q * event.slow_share, elapsed, slow_days)
        weight = fast + slow
        weights[event.key] = weight
        signed.append(weight * event.value)

    if cue is not None and cue not in weights:
        raise ValueError("unknown cue")
    if set(match).difference(weights):
        raise ValueError("match provided for unknown memory")

    # The extra unit of neutral mass restores the baseline as evidence fades.
    evidence = fsum(signed) / (1 + fsum(weights.values()))
    return Prediction(tuple(weights.items()), evidence, sigmoid(baseline + gain * evidence))
