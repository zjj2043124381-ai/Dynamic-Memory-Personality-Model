"""A prospective model of opening, choosing a question and revising a belief.

All coefficients are illustrative. The response to a revealed signal and the
influence of that signal on a future retrieval are separate outcomes.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from itertools import product
from math import fsum, log, log1p

from .memory import _finite, _unit, sigmoid
from .plasticity import Episode, Rule, State, _cues, _name, balanced_history


@dataclass(frozen=True)
class Preview:
    """Only information available before deciding to inspect the body."""

    owner: str
    day: float
    cues: tuple[str, ...]
    usefulness: float
    cost: float
    question_advantage: float = 0.0

    def __post_init__(self):
        _name(self.owner)
        _finite(self.day, "day")
        object.__setattr__(self, "cues", _cues(self.cues))
        _unit(self.usefulness, "usefulness")
        _unit(self.cost, "cost")
        if abs(_finite(self.question_advantage, "question_advantage")) > 1:
            raise ValueError("question advantage outside [-1,1]")


@dataclass(frozen=True)
class Signal:
    """A revealed observation about the proposition; one id per independent origin."""

    origin: str
    direction: int
    reliability: float

    def __post_init__(self):
        _name(self.origin)
        if type(self.direction) is not int or self.direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        if not 0.5 <= _unit(self.reliability, "reliability") < 1:
            raise ValueError("use a non-adversarial, fallible binary channel")


@dataclass(frozen=True)
class Gates:
    opening: bool = True
    question: bool = True
    assimilation: bool = True

    def __post_init__(self):
        if not all(type(v) is bool for v in (self.opening, self.question, self.assimilation)):
            raise ValueError("gate flags must be bool")


@dataclass(frozen=True)
class Forecast:
    prior: float
    relevance: float
    open_probability: float
    ask_positive_if_open: float


@dataclass(frozen=True)
class Outcome:
    forecast: Forecast
    posterior: float
    log_odds_change: float
    next_state: State


def anticipate(state: State, preview: Preview, gates: Gates = Gates()) -> Forecast:
    """Forecast two visible choices without reading an answer or a future label."""
    if preview.owner != state.owner or preview.day <= state.clock:
        raise ValueError("require a later opportunity for the same owner")
    read = state.read(preview.cues, preview.day)
    total = fsum(x for _, x in read.weights)
    relevance = total / (1.0 + total)
    tilt = 2.0 * read.probability - 1.0
    # Uncertainty plus relevance can make information attractive. The value of
    # asking a positive question does not determine the sign of its answer.
    value = 3.0 * (preview.usefulness - preview.cost)
    if gates.opening:
        value += 1.2 * relevance - 0.8 * tilt**2
    direction = 2.0 * preview.question_advantage
    if gates.question:
        direction += 2.5 * tilt
    return Forecast(read.probability, relevance, sigmoid(value), sigmoid(direction))


def receive(state: State, preview: Preview, body: Signal | None,
            gates: Gates = Gates(), rule: Rule = Rule()) -> Outcome:
    """One opportunity; a skipped body is unavailable, not a negative label.

    This experiment treats the preview as a retrieval cue only. The caller
    supplies a chronological stream. No opening event is inferred from a
    posterior. Reusing an origin contributes no new evidence or extra write.
    """
    before = anticipate(state, preview, gates)
    if body is None or any(t.event.key == body.origin for t in state.traces):
        return Outcome(before, before.prior, 0.0, state)
    r = body.reliability
    if r == 0.5:
        return Outcome(before, before.prior, 0.0, state)
    # Alignment changes the fraction of the log likelihood ratio admitted.
    tilt = 2.0 * before.prior - 1.0
    alpha = 0.75 + (0.25 * body.direction * tilt if gates.assimilation else 0.0)
    step = body.direction * alpha * (log(r) - log1p(-r))
    posterior = sigmoid(log(before.prior) - log1p(-before.prior) + step)
    # Attenuate both initial encoding and the effect on existing traces.
    # Plasticity still determines which old traces strengthen or weaken.
    confidence = alpha * (2.0 * r - 1.0)
    event = Episode(state.owner, body.origin, preview.day, preview.day,
                    preview.cues, body.direction, confidence)
    after = state.observe([event], replace(rule, rate=rule.rate * confidence))
    return Outcome(before, posterior, step, after)


def _measures(state: State, offer: Preview, signal: Signal, gates: Gates) -> dict:
    observed = receive(state, offer, signal, gates)
    f = observed.forecast
    return {
        **asdict(f),
        "posterior_given_body": observed.posterior,
        "log_odds_change": observed.log_odds_change,
        "future_probe": observed.next_state.read(offer.cues, offer.day + 7).probability,
        "joint_open_positive": f.open_probability * f.ask_positive_if_open,
    }


def intervention() -> dict:
    """Identical prefix except for an isolated target-strength intervention."""
    state = balanced_history(0.90, "strong")
    event = Episode(state.owner, "intervention", 1, 1, ("B",), -1)
    written = state.observe([event])
    # Keep the new event and every other update, restore only the target.
    restored = State(written.owner, tuple(
        replace(t, strength=0.90) if t.event.key == "target" else t
        for t in written.traces))
    offer = Preview("demo", 8, ("A",), 0.6, 0.5)
    body = Signal("independent", -1, 0.8)
    results = {}
    for name, gates in (("full", Gates()), ("no_opening", Gates(opening=False)),
                        ("no_question", Gates(question=False)),
                        ("no_assimilation", Gates(assimilation=False))):
        a, b = (_measures(s, offer, body, gates) for s in (written, restored))
        results[name] = {k: a[k] - b[k] for k in a}
    return {"written_strength": next(t.strength for t in written.traces if t.event.key == "target"),
            "restored_strength": 0.90, "written_minus_restored": results}


def _exact(p):
    """Use the shortest decimal representation, or keep count ratios exact."""
    if isinstance(p, Fraction):
        if not 0 <= p <= 1:
            raise ValueError("probability outside [0,1]")
        return p
    return Fraction(str(_unit(p, "probability")))


def missing_binary(positive, observed, assigned):
    """Fixed finite cohort; missing binary answers may take either value.

    Assumes observations are the target responses. A forced display that
    changes the response, or an undefined response, needs a different model.
    """
    if (any(type(k) is not int for k in (positive, observed, assigned))
            or not 0 <= positive <= observed <= assigned or not assigned):
        raise ValueError("need 0 <= positive <= observed <= assigned and assigned > 0")
    return Fraction(positive, assigned), Fraction(positive + assigned - observed, assigned)


def _orientations(rows):
    """Each entry is a closed interval. Fix the first readout increasing."""
    cells = [[(_exact(lo), _exact(hi)) for lo, hi in row] for row in rows]
    if not cells or any(len(row) != 3 for row in cells):
        raise ValueError("need one row of three intervals per condition")
    if any(lo > hi for row in cells for lo, hi in row):
        raise ValueError("reversed interval")
    for end in product("+-", repeat=2):
        signs = "+" + "".join(end)
        boxes = [[(lo, hi) if s == "+" else (1 - hi, 1 - lo)
                  for s, (lo, hi) in zip(signs, row)] for row in cells]
        # i must precede j until at least half this gap is absorbed on each side.
        edges = []
        for i, x in enumerate(boxes):
            for j, y in enumerate(boxes):
                gap = max(yl - xu for (_, xu), (yl, _) in zip(x, y))
                if gap > 0:
                    edges.append((i, j, gap / 2))
        yield signs, boxes, edges


def _order(n, edges, radius, *, just_below=False):
    graph = TopologicalSorter()
    for i in range(n):
        graph.add(i)
    for i, j, threshold in edges:
        if threshold > radius or (just_below and threshold == radius):
            graph.add(j, i)
    try:
        return list(graph.static_order()), None
    except CycleError as error:
        return None, error.args[1]


def single_axis(points, tolerance=0.0):
    """Check a common order for three readouts with unknown monotone signs."""
    eps = _exact(tolerance)
    rows = [[(p, p) for p in row] for row in points]
    cycles = {}
    for signs, boxes, edges in _orientations(rows):
        order, cycle = _order(len(boxes), edges, eps)
        if order is not None:
            return {"feasible": True, "directions": signs, "order": order}
        cycles[signs] = cycle
    return {"feasible": False, "cycles": cycles}


def axis_fit(intervals):
    """Minimum uniform expansion of independent closed probability intervals.

    A threshold removes a forced-order edge exactly at equality. A feasible
    topological order gives an explicit completion. When a positive expansion
    is necessary, one cycle per orientation certifies that every smaller
    radius is insufficient. This is a deterministic distance, not a p-value.
    """
    candidates = list(_orientations(intervals))
    radii = sorted({Fraction(0)} | {r for _, _, edges in candidates for _, _, r in edges})

    def find(radius):
        for signs, boxes, edges in candidates:
            order, _ = _order(len(boxes), edges, radius)
            if order is not None:
                return signs, boxes, order
        return None

    low, high = 0, len(radii) - 1
    while low < high:
        mid = (low + high) // 2
        if find(radii[mid]) is None:
            low = mid + 1
        else:
            high = mid
    r = radii[low]
    signs, boxes, order = find(r)
    fitted = [None] * len(order)
    current = [Fraction(0)] * 3
    for i in order:
        for k, (lower, upper) in enumerate(boxes[i]):
            current[k] = max(current[k], lower - r)
            if current[k] > upper + r:
                raise ArithmeticError("invalid completion")
        fitted[i] = [float(u if s == "+" else 1 - u) for u, s in zip(current, signs)]
    cycles = {}
    if r:
        for label, oriented, edges in candidates:
            _, cycle = _order(len(oriented), edges, r, just_below=True)
            if cycle is None:
                raise ArithmeticError("absent lower-bound certificate")
            cycles[label] = cycle
    return dict(feasible=not r, min_radius=float(r), exact_radius=str(r),
                directions=signs, order=order, fitted=fitted, cycles_below=cycles)


def selection_examples():
    """Sampling and aggregation can both manufacture an ordering conflict."""
    def exact(rows):
        return axis_fit([[(p, p) for p in row] for row in rows])

    # An opening is always measured; question and binary judgement are
    # observed only among openers. Treat the question as a potential response.
    selected, completed = [], []
    for opened, yes in ((30, 15), (30, 27), (70, 35), (70, 63)):
        selected.append([Fraction(opened, 100), Fraction(1, 2), Fraction(yes, opened)])
        completed.append([missing_binary(opened, 100, 100),
                          missing_binary(opened // 2, opened, 100),
                          missing_binary(yes, opened, 100)])
    # Different condition order within two types, but both have positive links.
    left = [(1, 1, 5), (2, 2, 5), (3, 8, 5), (9, 9, 5)]
    right = [(1, 1, 5), (2, 2, 5), (9, 9, 5), (8, 3, 5)]
    pooled = [[Fraction(a + b, 20) for a, b in zip(x, y)] for x, y in zip(left, right)]
    individuals = [exact([[Fraction(x, 10) for x in row] for row in rows])
                   for rows in (left, right)]
    return dict(openers=exact(selected), all_assigned=axis_fit(completed),
                individuals=individuals, pooled=exact(pooled))


def crossed_design() -> dict:
    """Illustrative forced-exposure readouts, not a claim about human rates."""
    state = State("demo")
    records = []
    for usefulness in (0.2, 0.8):
        for reliability in (0.55, 0.90):
            preview = Preview("demo", 1, ("A",), usefulness, 0.50)
            r = receive(state, preview, Signal("report", 1, reliability))
            f = r.forecast
            records.append([f.open_probability, f.ask_positive_if_open, r.posterior])
    return {"order": "low/low, low/high, high/low, high/high", "points": records,
            "tolerance_005": single_axis(records, 0.05),
            "tolerance_020": single_axis(records, 0.20)}


def feedback() -> dict:
    """Four coupled paths: selection and conditional updating can dissociate."""
    state = balanced_history(0.90, "weak")
    first = Preview("demo", 1, ("B",), 0.80, 0.20)
    next_offer = Preview("demo", 8, ("A",), 0.50, 0.50)
    body = Signal("evidence", -1, 0.90)
    rows = {}
    for name, signal, mode in (("skip", None, "full"), ("append", body, "append"),
                               ("plastic", body, "full"),
                               ("uninformative", Signal("noise", 1, 0.5), "full")):
        r = receive(state, first, signal, rule=Rule(mode=mode))
        rows[name] = {
            "initial_open": r.forecast.open_probability,
            "initial_posterior": r.posterior,
            "old_strength": next(t.strength for t in r.next_state.traces if t.event.key == "target"),
            "later": _measures(r.next_state, next_offer, Signal("independent", 1, 0.80), Gates()),
        }
    return rows


def demo() -> dict:
    return {"intervention": intervention(), "crossed": crossed_design(), "feedback": feedback(),
            "selection": selection_examples()}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
