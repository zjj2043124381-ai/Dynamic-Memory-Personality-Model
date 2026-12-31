"""Deterministic synthetic counterexamples for surprise-based memory policies.

The fixtures have a common schema.  ``surprise`` is an observable ranking
signal, ``value`` is the held-out utility gained by reading the item and
``cost`` is paid whenever the item is selected.  A policy is allowed to rank
by surprise or by a separately trained value score, but evaluation always
uses the held-out ``value`` field.

Three fixtures target distinct failure modes:

* low-surprise/high-value: useful information is familiar and therefore has
  little surprise.  Surprise-only routing under-reads it.
* high-surprise/low-value: startling events are mostly distractors.  The
  surprise policy spends a fixed budget on low-return items.
* Noisy-TV: a stream of independent high-surprise noise has no predictive
  value.  It tests that a policy does not mistake salience for EVI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from random import Random
from typing import Iterable, Sequence

from .metrics import evaluate_budget


@dataclass(frozen=True)
class Event:
    """One candidate read in a synthetic stream."""

    event_id: str
    surprise: float
    value: float
    cost: float = 0.10
    informative: bool = True
    source: str = "synthetic"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _check_event(event: Event) -> Event:
    if not event.event_id:
        raise ValueError("event_id must be nonempty")
    if not 0 <= event.surprise <= 1:
        raise ValueError("surprise must be in [0, 1]")
    if event.cost < 0:
        raise ValueError("cost must be nonnegative")
    return event


def _validate(events: Iterable[Event]) -> list[Event]:
    rows = [_check_event(e) for e in events]
    if not rows:
        raise ValueError("events must be nonempty")
    if len({e.event_id for e in rows}) != len(rows):
        raise ValueError("event_id values must be unique")
    return rows


def low_surprise_high_value(*, n: int = 12) -> list[Event]:
    """Useful familiar traces plus startling distractors.

    The first half has low surprise and high value.  The second half is the
    converse.  ``n`` must be even so each side has equal mass.
    """
    if type(n) is not int or n < 4 or n % 2:
        raise ValueError("n must be an even integer >= 4")
    half = n // 2
    useful = [Event(f"lshv-useful-{i}", 0.08 + 0.01 * (i % 3),
                    1.25 + 0.05 * (i % 4), cost=0.10,
                    informative=True, source="familiar-history")
              for i in range(half)]
    distractors = [Event(f"lshv-distractor-{i}", 0.82 + 0.01 * (i % 3),
                         0.04 + 0.01 * (i % 2), cost=0.10,
                         informative=False, source="salient-but-redundant")
                   for i in range(half)]
    return useful + distractors


def high_surprise_low_value(*, n: int = 12) -> list[Event]:
    """High-surprise distractors dominate the surprise ranking."""
    if type(n) is not int or n < 4 or n % 2:
        raise ValueError("n must be an even integer >= 4")
    half = n // 2
    distractors = [Event(f"hslv-noise-{i}", 0.90 + 0.01 * (i % 3),
                         0.01 + 0.005 * (i % 2), cost=0.12,
                         informative=False, source="surprising-noise")
                   for i in range(half)]
    useful = [Event(f"hslv-useful-{i}", 0.12 + 0.01 * (i % 3),
                    0.58 + 0.04 * (i % 4), cost=0.12,
                    informative=True, source="quiet-signal")
              for i in range(half)]
    return distractors + useful


def noisy_tv(*, n: int = 16, seed: int = 606) -> list[Event]:
    """Independent high-surprise observations with zero expected value.

    The local random generator makes values deterministic for a recorded
    experiment while keeping the stream independent of the global RNG.  A
    small quiet-signal subset is included as a positive control for a budgeted
    policy.  The high-surprise ``tv`` rows are explicitly marked
    ``informative=False``.
    """
    if type(n) is not int or n < 6:
        raise ValueError("n must be an integer >= 6")
    rng = Random(seed)
    tv_count = n - max(2, n // 4)
    rows = [Event(f"noisy-tv-{i}", 0.91 + 0.08 * rng.random(),
                  0.0, cost=0.15, informative=False, source="noisy-TV")
            for i in range(tv_count)]
    rows.extend(Event(f"noisy-tv-signal-{i}", 0.16 + 0.03 * i,
                      0.48 + 0.04 * i, cost=0.15,
                      informative=True, source="quiet-predictive-signal")
                for i in range(n - tv_count))
    return rows


def synthetic_counterexamples(*, seed: int = 606) -> dict[str, list[Event]]:
    """Return all three named fixtures with a stable seed for Noisy-TV."""
    return {
        "low_surprise_high_value": low_surprise_high_value(),
        "high_surprise_low_value": high_surprise_low_value(),
        "noisy_tv": noisy_tv(seed=seed),
    }


def select_top(events: Sequence[Event], budget: int, *, key: str = "surprise") -> list[int]:
    """Select ``budget`` event indices by a frozen observable score."""
    rows = _validate(events)
    if type(budget) is not int or not 0 < budget <= len(rows):
        raise ValueError("budget must be an integer in [1, len(events)]")
    if key not in {"surprise", "value", "cost_adjusted_value"}:
        raise ValueError("key must be surprise, value or cost_adjusted_value")
    if key == "cost_adjusted_value":
        score = lambda e: e.value - e.cost
    else:
        score = lambda e: getattr(e, key)
    return sorted(range(len(rows)), key=lambda i: (-score(rows[i]), i))[:budget]


def surprise_policy(events: Sequence[Event], budget: int) -> list[int]:
    """Budgeted policy that uses surprise alone, without held-out value."""
    return select_top(events, budget, key="surprise")


def value_policy(events: Sequence[Event], budget: int, *, cost_penalty: float = 1.0) -> list[int]:
    """Oracle value ranking used only as a sensitivity upper bound.

    The oracle uses the same cost penalty as the metric.  It is an upper bound
    on a fixed-budget policy under that declared objective, not a free oracle
    that silently optimizes a different cost convention.
    """
    if cost_penalty < 0:
        raise ValueError("cost_penalty must be nonnegative")
    rows = _validate(events)
    if type(budget) is not int or not 0 < budget <= len(rows):
        raise ValueError("budget must be an integer in [1, len(events)]")
    return sorted(range(len(rows)),
                  key=lambda i: (-(rows[i].value - cost_penalty * rows[i].cost), i))[:budget]


def run_counterexample(
    events: Sequence[Event],
    *,
    budget: int,
    cost_penalty: float = 1.0,
    baseline_value: float = 0.0,
) -> dict[str, object]:
    """Compare surprise routing with the held-out value upper bound.

    This function returns selected indices and the complete value/cost report
    for both policies.  It does not tune a threshold on the same outcomes.
    """
    rows = _validate(events)
    values = [e.value for e in rows]
    costs = [e.cost for e in rows]
    baseline = [baseline_value] * len(rows)
    surprise = surprise_policy(rows, budget)
    oracle = value_policy(rows, budget, cost_penalty=cost_penalty)
    surprise_report = evaluate_budget(values, baseline, costs, budget=budget,
                                      cost_penalty=cost_penalty,
                                      scores=[e.surprise for e in rows])
    oracle_report = evaluate_budget(values, baseline, costs, budget=budget,
                                    cost_penalty=cost_penalty,
                                    scores=[e.value - cost_penalty * e.cost for e in rows])
    # Keep an explicit check that the reports and selection helpers use the
    # same stable ranking.  It catches accidental sorting by held-out values.
    if surprise_report["indices"] != surprise or oracle_report["indices"] != oracle:
        raise AssertionError("ranking and budget report disagree")
    return {
        "budget": budget,
        "surprise": surprise_report,
        "oracle_value": oracle_report,
        "oracle_minus_surprise_net_delta_v": float(
            oracle_report["net_delta_v"] - surprise_report["net_delta_v"]),
        "events": [event.as_dict() for event in rows],
    }


