"""Small, dependency-free retrieval baselines for the second-round study.

The module deliberately keeps the learner's information set explicit.  A query
may read records whose ``step`` is at or before the query step.  Records from a
future step are rejected and are never used for ranking, scoring, or logging.
The four primary strategies are :func:`full_read`, :func:`window`,
:func:`dynamic_q`, and :func:`query_value`.  ``dynamic_q`` initially uses the
same frozen scorer as ``query_value``.  The controls (``q_only``,
``no_memory``, ``random_q``, and ``frozen_q``) are implemented without adding a
second source of labels or outcomes.

Only Python's standard library is used.  ``run_synthetic`` is a small smoke
experiment rather than a claim about real data.  Its selection logs contain
the candidate record identifiers and the chosen path, but no future outcome.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp, isfinite, log, sqrt
from random import Random
from typing import Iterable, Mapping, Sequence


Vector = tuple[float, ...]


def _vector(value: Sequence[float] | float | int, name: str) -> Vector:
    """Normalize a scalar or finite sequence to a non-empty tuple."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite scalar or sequence")
    if isinstance(value, (int, float)):
        result = (float(value),)
    else:
        try:
            result = tuple(float(x) for x in value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name} must be a finite scalar or sequence") from None
    if not result or any(not isfinite(x) for x in result):
        raise ValueError(f"{name} must be nonempty and finite")
    return result


def _dot(a: Vector, b: Vector) -> float:
    if len(a) != len(b):
        raise ValueError("query and record keys must have the same dimension")
    return sum(x * y for x, y in zip(a, b))


def _cosine(a: Vector, b: Vector) -> float:
    """Bounded query-key affinity used by all scorers."""
    dot = _dot(a, b)
    na = sqrt(sum(x * x for x in a))
    nb = sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """One immutable memory item available to a later query."""

    record_id: str
    step: int
    key: Vector | Sequence[float] | float | int
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id:
            raise ValueError("record_id must be a nonempty string")
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0:
            raise ValueError("step must be a nonnegative integer")
        key = _vector(self.key, "key")
        value = float(self.value)
        if not isfinite(value):
            raise ValueError("value must be finite")
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "value", value)


@dataclass(frozen=True, slots=True)
class Query:
    """A query available at one point in the sequence.

    It intentionally has no outcome or target field.  Future outcomes belong to
    the evaluation harness and cannot enter a selection path.
    """

    query_id: str
    step: int
    key: Vector | Sequence[float] | float | int

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id:
            raise ValueError("query_id must be a nonempty string")
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0:
            raise ValueError("step must be a nonnegative integer")
        object.__setattr__(self, "key", _vector(self.key, "key"))


@dataclass(frozen=True, slots=True)
class Candidate:
    """A ranked candidate.  ``affinity`` is query-key similarity."""

    record_id: str
    affinity: float
    contribution: float


@dataclass(frozen=True, slots=True)
class Selection:
    """A frozen scorer result and an auditable selection path."""

    score: float
    probability: float
    candidate_ids: tuple[str, ...]
    chosen_path: tuple[str, ...]
    query: Vector
    strategy: str
    q_only: bool = False
    no_memory: bool = False
    random_q: bool = False
    frozen_q: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return JSON-safe output, including the required path fields."""
        return asdict(self)


@dataclass
class RecurrentQState:
    """Online action-value state for a read/skip gate.

    The state is updated only after a query's outcome is supplied to
    :func:`run_recurrent_q`.  It is therefore unavailable to the current
    selection and cannot leak future labels into the path log.
    """

    q_read: float = 0.5
    q_skip: float = 0.5
    alpha: float = 0.25
    read_calls: int = 0
    skip_calls: int = 0
    updates: int = 0

    def __post_init__(self) -> None:
        if not (0.0 < float(self.alpha) <= 1.0):
            raise ValueError("alpha must be in (0, 1]")

    def choose(self, *, budget_left: int) -> tuple[str, float, float]:
        """Choose read or skip from current action values.

        Ties resolve to read while budget remains, making the first decision
        deterministic and auditable.  ``budget_left`` is a hard per-run read
        budget and is never inferred from an outcome.
        """
        if budget_left <= 0:
            self.skip_calls += 1
            return "skip", self.q_read, self.q_skip
        if self.q_read >= self.q_skip:
            self.read_calls += 1
            return "read", self.q_read, self.q_skip
        self.skip_calls += 1
        return "skip", self.q_read, self.q_skip

    def observe(self, action: str, reward: float) -> None:
        """Update the selected action after the externally supplied outcome."""
        reward = float(reward)
        if not isfinite(reward):
            raise ValueError("reward must be finite")
        if action not in {"read", "skip"}:
            raise ValueError("action must be read or skip")
        old = self.q_read if action == "read" else self.q_skip
        new = old + self.alpha * (reward - old)
        if action == "read":
            self.q_read = new
        else:
            self.q_skip = new
        self.updates += 1


@dataclass(frozen=True, slots=True)
class CostLedger:
    """Comparable retrieval and maintenance costs for one run."""

    queries: int
    read_calls: int
    skipped_calls: int
    records_scanned: int
    writes: int
    recoveries: int
    read_budget: int
    latency_units: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _sigmoid(x: float) -> float:
    z = exp(-abs(x))
    return 1.0 / (1.0 + z) if x >= 0 else z / (1.0 + z)


def _validate_records(records: Iterable[MemoryRecord]) -> tuple[MemoryRecord, ...]:
    result = tuple(records)
    if any(not isinstance(row, MemoryRecord) for row in result):
        raise ValueError("records must contain MemoryRecord objects")
    ids = [row.record_id for row in result]
    if len(set(ids)) != len(ids):
        raise ValueError("record_id values must be unique")
    return result


def _resolve_q(
    query: Query,
    *,
    random_q: bool,
    frozen_q: Sequence[float] | float | int | None,
    rng: Random | None,
) -> tuple[Vector, bool]:
    if random_q and frozen_q is not None:
        raise ValueError("random_q and frozen_q cannot be combined")
    if frozen_q is not None:
        q = _vector(frozen_q, "frozen_q")
        return q, True
    if random_q:
        if rng is None:
            raise ValueError("random_q requires an explicit Random instance")
        q = tuple(rng.uniform(-1.0, 1.0) for _ in query.key)
        return q, False
    return query.key, False


def _candidates(
    query: Query,
    records: tuple[MemoryRecord, ...],
    q: Vector,
    *,
    window: int | None,
    decay: float,
    q_only: bool,
) -> tuple[Candidate, ...]:
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < 0):
        raise ValueError("window must be a nonnegative integer or None")
    if not isfinite(decay) or decay <= 0:
        raise ValueError("decay must be a positive finite number")
    out = []
    for row in records:
        # This is the only temporal gate.  A future record is not a candidate.
        age = query.step - row.step
        if age < 0 or (window is not None and age > window):
            continue
        affinity = _cosine(q, row.key)
        recency = exp(-age / decay)
        contribution = affinity * recency if q_only else affinity * row.value * recency
        out.append(Candidate(row.record_id, affinity, contribution))
    # Stable record-id tie breaking makes logs reproducible across platforms.
    return tuple(sorted(out, key=lambda row: (-row.affinity, row.record_id)))


def select(
    query: Query,
    records: Iterable[MemoryRecord],
    *,
    strategy: str = "full_read",
    window: int | None = None,
    top_k: int = 1,
    q_only: bool = False,
    no_memory: bool = False,
    random_q: bool = False,
    frozen_q: Sequence[float] | float | int | None = None,
    rng: Random | None = None,
    decay: float = 8.0,
) -> Selection:
    """Score and rank memories using only records available to ``query``.

    ``full_read`` reads all past records, ``window`` applies the supplied age
    cutoff, and ``dynamic_q``/``query_value`` use the same frozen query-value
    scorer for this minimal baseline.  ``top_k`` only affects the logged chosen
    path.  The returned probability is the sigmoid of the mean contribution,
    with a neutral 0.5 prediction for ``no_memory``.
    """
    if not isinstance(query, Query):
        raise ValueError("query must be a Query")
    records = _validate_records(records)
    aliases = {"full": "full_read", "windowed": "window", "dynamic": "dynamic_q",
               "query-value": "query_value", "query_value": "query_value"}
    strategy = aliases.get(strategy, strategy)
    if strategy not in {"full_read", "window", "dynamic_q", "query_value"}:
        raise ValueError(f"unknown strategy: {strategy}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if random_q and frozen_q is not None:
        raise ValueError("random_q and frozen_q cannot be combined")
    if no_memory:
        return Selection(0.0, 0.5, (), (), query.key, strategy,
                         q_only=q_only, no_memory=True, random_q=random_q,
                         frozen_q=frozen_q is not None)
    if strategy == "window" and window is None:
        raise ValueError("window strategy requires window")
    if strategy != "window":
        window = None
    q, was_frozen = _resolve_q(query, random_q=random_q, frozen_q=frozen_q, rng=rng)
    candidates = _candidates(query, records, q, window=window, decay=decay, q_only=q_only)
    ids = tuple(row.record_id for row in candidates)
    chosen = tuple(row.record_id for row in candidates[:top_k])
    if not candidates:
        score = 0.0
    elif q_only:
        score = sum(row.contribution for row in candidates) / len(candidates)
    else:
        score = sum(row.contribution for row in candidates) / len(candidates)
    return Selection(score, _sigmoid(score), ids, chosen, q, strategy,
                     q_only=q_only, no_memory=False, random_q=random_q,
                     frozen_q=was_frozen)


def full_read(query: Query, records: Iterable[MemoryRecord], **kwargs: object) -> Selection:
    """Read and rank every record at or before the query step."""
    return select(query, records, strategy="full_read", **kwargs)


def window(query: Query, records: Iterable[MemoryRecord], *, size: int, **kwargs: object) -> Selection:
    """Read and rank records no older than ``size`` steps."""
    return select(query, records, strategy="window", window=size, **kwargs)


def dynamic_q(query: Query, records: Iterable[MemoryRecord], **kwargs: object) -> Selection:
    """Minimal dynamic-Q baseline using the frozen query-value scorer."""
    return select(query, records, strategy="dynamic_q", **kwargs)


def query_value(query: Query, records: Iterable[MemoryRecord], **kwargs: object) -> Selection:
    """Query-value scorer.  Values affect contribution after key matching."""
    return select(query, records, strategy="query_value", **kwargs)


def q_only(query: Query, records: Iterable[MemoryRecord], **kwargs: object) -> Selection:
    """Control that uses query-key affinity while ignoring record values."""
    return select(query, records, q_only=True, **kwargs)


def no_memory(query: Query, records: Iterable[MemoryRecord] = (), **kwargs: object) -> Selection:
    """Constant 0.5 control with an empty candidate and chosen path."""
    return select(query, records, no_memory=True, **kwargs)


def randomQ(query: Query, records: Iterable[MemoryRecord], *, rng: Random,
            **kwargs: object) -> Selection:
    """Random-query control with an explicit random stream."""
    return select(query, records, random_q=True, rng=rng, **kwargs)


def frozenQ(query: Query, records: Iterable[MemoryRecord], *, q: Sequence[float] | float | int,
            **kwargs: object) -> Selection:
    """Frozen-query control using the supplied query vector for every call."""
    return select(query, records, frozen_q=q, **kwargs)


def _recurrent_candidates(query: Query, records: tuple[MemoryRecord, ...],
                          *, window_size: int | None, decay: float) -> tuple[Candidate, ...]:
    """Return the same frozen query-value candidates used by controls."""
    return _candidates(query, records, query.key, window=window_size,
                       decay=decay, q_only=False)


def run_recurrent_q(data: SyntheticData, *, read_budget: int | None = None,
                    window_size: int | None = None, alpha: float = 0.25,
                    seed: int = 1) -> dict[str, object]:
    """Run a real online read/skip Q gate with an explicit budget.

    The gate learns values for two actions, ``read`` and ``skip``.  A query is
    selected first using only the current state and available records.  The
    held-out outcome is used only after that decision to update the state.  A
    separate frozen-scoring baseline can therefore be compared at the same
    read budget without sharing future labels.
    """
    if not isinstance(data, SyntheticData):
        raise ValueError("data must be SyntheticData")
    if read_budget is None:
        read_budget = len(data.queries)
    if isinstance(read_budget, bool) or not isinstance(read_budget, int) or read_budget < 0:
        raise ValueError("read_budget must be a nonnegative integer")
    if window_size is not None and (isinstance(window_size, bool) or
                                    not isinstance(window_size, int) or window_size < 0):
        raise ValueError("window_size must be a nonnegative integer or None")
    state = RecurrentQState(alpha=alpha)
    rng = Random(seed)
    paths: list[dict[str, object]] = []
    losses: list[float] = []
    correct = 0
    scans = 0
    writes = 0
    for index, query in enumerate(data.queries):
        budget_left = read_budget - state.read_calls
        action, q_read_before, q_skip_before = state.choose(budget_left=budget_left)
        available = tuple(row for row in data.records if row.step <= query.step and
                          (window_size is None or query.step - row.step <= window_size))
        candidate_ids = tuple(row.record_id for row in available)
        if action == "read":
            result = select(query, data.records, strategy="query_value",
                            window=window_size if window_size is not None else None)
            # ``query_value`` has no window arm, so apply the explicit filter by
            # scoring candidates directly when a finite window is requested.
            if window_size is not None:
                candidates = _recurrent_candidates(query, tuple(data.records),
                                                  window_size=window_size, decay=8.0)
                candidate_ids = tuple(row.record_id for row in candidates)
                score = sum(row.contribution for row in candidates) / len(candidates) if candidates else 0.0
                result = Selection(score, _sigmoid(score), candidate_ids,
                                   candidate_ids[:1], query.key, "dynamic_q_recurrent")
            scans += len(candidate_ids)
            writes += 1
            p = min(.999999, max(.000001, result.probability))
            chosen = result.chosen_path
        else:
            p = 0.5
            chosen = ()
        y = data.outcomes[index]
        loss = -(y * log(p) + (1 - y) * log(1 - p))
        losses.append(loss)
        is_correct = int((p >= .5) == bool(y))
        correct += is_correct
        # Reward is computed only after the path is committed.  Read receives
        # its correctness gain over the current-only 0.5 baseline.
        reward = float(is_correct)
        state.observe(action, reward)
        paths.append({
            "query_id": query.query_id,
            "candidate_ids": candidate_ids,
            "chosen_path": chosen,
            "action": action,
            "q_read_before": q_read_before,
            "q_skip_before": q_skip_before,
            "budget_left_before": budget_left,
            "strategy": "dynamic_q_recurrent",
        })
    ledger = CostLedger(
        queries=len(data.queries), read_calls=state.read_calls,
        skipped_calls=state.skip_calls, records_scanned=scans, writes=writes,
        recoveries=0, read_budget=read_budget, latency_units=scans + writes,
    )
    return {
        "synthetic": True,
        "design": {"seed": seed, "read_budget": read_budget,
                   "window": window_size, "alpha": alpha,
                   "future_fields_in_selection_log": False},
        "results": {"accuracy": correct / len(data.queries),
                    "log_loss": sum(losses) / len(losses)},
        "selection_path": paths,
        "cost_ledger": ledger.to_dict(),
        "final_q": {"read": state.q_read, "skip": state.q_skip,
                    "updates": state.updates},
    }


def run_equal_budget_baseline(data: SyntheticData, *, strategy: str = "query_value",
                              read_budget: int | None = None,
                              window_size: int | None = None,
                              seed: int = 1) -> dict[str, object]:
    """Frozen scorer baseline with the same maximum number of read calls."""
    if read_budget is None:
        read_budget = len(data.queries)
    if isinstance(read_budget, bool) or not isinstance(read_budget, int) or read_budget < 0:
        raise ValueError("read_budget must be a nonnegative integer")
    rng = Random(seed)
    calls = min(read_budget, len(data.queries))
    paths: list[dict[str, object]] = []
    losses: list[float] = []
    correct = 0
    scans = 0
    for index, query in enumerate(data.queries):
        action = "read" if index < calls else "skip"
        if action == "read":
            if strategy == "window":
                if window_size is None:
                    raise ValueError("window_size required for window baseline")
                result = window(query, data.records, size=window_size)
            else:
                result = query_value(query, data.records)
            candidate_ids = result.candidate_ids
            p = min(.999999, max(.000001, result.probability))
            scans += len(candidate_ids)
            chosen = result.chosen_path
        else:
            candidate_ids, chosen, p = (), (), 0.5
        y = data.outcomes[index]
        losses.append(-(y * log(p) + (1 - y) * log(1 - p)))
        correct += int((p >= .5) == bool(y))
        paths.append({"query_id": query.query_id, "candidate_ids": candidate_ids,
                      "chosen_path": chosen, "action": action,
                      "strategy": f"{strategy}_equal_budget"})
    ledger = CostLedger(len(data.queries), calls, len(data.queries) - calls,
                        scans, calls, 0, read_budget, scans + calls)
    return {"synthetic": True,
            "design": {"seed": seed, "read_budget": read_budget,
                       "window": window_size, "future_fields_in_selection_log": False},
            "results": {"accuracy": correct / len(data.queries),
                        "log_loss": sum(losses) / len(losses)},
            "selection_path": paths, "cost_ledger": ledger.to_dict()}


def run_recurrent_suite(seed: int = 1, *, read_budget: int | None = None,
                        window_size: int = 4, n_records: int = 24,
                        n_queries: int = 12, alpha: float = 0.25) -> dict[str, object]:
    """Compare recurrent-Q and frozen controls on one paired synthetic stream."""
    data = synthetic_data(seed, n_records=n_records, n_queries=n_queries)
    if read_budget is None:
        read_budget = n_queries
    return {
        "dynamic_q_recurrent": run_recurrent_q(data, read_budget=read_budget,
                                                window_size=window_size, alpha=alpha,
                                                seed=seed),
        "query_value_equal_budget": run_equal_budget_baseline(
            data, strategy="query_value", read_budget=read_budget, seed=seed),
        "window_equal_budget": run_equal_budget_baseline(
            data, strategy="window", read_budget=read_budget,
            window_size=window_size, seed=seed),
    }


# Explicit scorer aliases are convenient for callers that prefer ``score_*``.
score_full_read = full_read
score_window = window
score_dynamic_q = dynamic_q
score_query_value = query_value


@dataclass(frozen=True, slots=True)
class SyntheticData:
    records: tuple[MemoryRecord, ...]
    queries: tuple[Query, ...]
    outcomes: tuple[int, ...]


def synthetic_data(seed: int = 1, *, n_records: int = 24, n_queries: int = 12,
                   dimensions: int = 4) -> SyntheticData:
    """Generate a deterministic toy stream with outcomes held outside queries."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if min(n_records, n_queries, dimensions) < 1:
        raise ValueError("n_records, n_queries, and dimensions must be positive")
    rng = Random(seed)
    records = []
    for i in range(n_records):
        key = tuple(1.0 if j == i % dimensions else 0.0 for j in range(dimensions))
        # A small deterministic signal plus noise creates positive and negative values.
        value = (1.0 if rng.random() < .6 else -1.0) * (.5 + rng.random())
        records.append(MemoryRecord(f"m{i}", i, key, value))
    queries, outcomes = [], []
    for i in range(n_queries):
        step = n_records + i
        key = tuple(1.0 if j == i % dimensions else 0.0 for j in range(dimensions))
        query = Query(f"q{i}", step, key)
        # Generate labels from past records only.  They are never passed to select.
        probe = select(query, records, strategy="query_value")
        noisy = probe.score + rng.uniform(-.35, .35)
        outcomes.append(int(noisy >= 0))
        queries.append(query)
    return SyntheticData(tuple(records), tuple(queries), tuple(outcomes))


def _run_strategy(data: SyntheticData, strategy: str, *, window_size: int,
                  q_only: bool = False, no_memory: bool = False,
                  random_q: bool = False, frozen: bool = False,
                  seed: int = 1) -> tuple[dict[str, float], list[dict[str, object]]]:
    rng = Random(seed)
    frozen_q: Vector | None = data.queries[0].key if frozen and data.queries else None
    logs = []
    correct = 0
    losses = []
    for i, query in enumerate(data.queries):
        kwargs: dict[str, object] = dict(q_only=q_only, no_memory=no_memory,
                                         random_q=random_q, rng=rng)
        if frozen_q is not None:
            kwargs["frozen_q"] = frozen_q
        if strategy == "window":
            kwargs["window"] = window_size
        result = select(query, data.records, strategy=strategy, **kwargs)
        y = data.outcomes[i]
        p = min(.999999, max(.000001, result.probability))
        losses.append(-(y * log(p) + (1-y) * log(1-p)))
        correct += int((p >= .5) == bool(y))
        row = result.to_dict()
        row["query_id"] = query.query_id
        # ``outcome`` intentionally does not enter a selection path log.
        logs.append(row)
    return {"accuracy": correct / len(data.queries), "log_loss": sum(losses) / len(losses)}, logs


def run_synthetic(seed: int = 1, *, strategy: str = "dynamic_q", window_size: int = 4,
                  n_records: int = 24, n_queries: int = 12,
                  controls: bool = True) -> dict[str, object]:
    """Run one minimal synthetic condition and optional controls.

    The top-level result omits labels and outcomes.  ``selection_path`` entries
    expose ``candidate_ids`` and ``chosen_path`` for audit while retaining the
    temporal information barrier.
    """
    data = synthetic_data(seed, n_records=n_records, n_queries=n_queries)
    specs: Mapping[str, dict[str, object]] = {
        strategy: dict(strategy=strategy),
    }
    if controls:
        specs = dict(specs)
        specs.update({
            "q_only": dict(strategy=strategy, q_only=True),
            "no_memory": dict(strategy=strategy, no_memory=True),
            "randomQ": dict(strategy=strategy, random_q=True),
            "frozenQ": dict(strategy=strategy, frozen=True),
        })
    results: dict[str, object] = {}
    paths: dict[str, list[dict[str, object]]] = {}
    for name, options in specs.items():
        metrics, log = _run_strategy(data, **options, window_size=window_size, seed=seed + 17)
        results[name] = metrics
        paths[name] = log
    return {
        "synthetic": True,
        "design": {"seed": seed, "records": n_records, "queries": n_queries,
                   "strategy": strategy, "window": window_size,
                   "future_fields_in_selection_log": False},
        "results": results,
        "selection_path": paths,
    }


def run_suite(seed: int = 1, *, window_size: int = 4, n_records: int = 24,
              n_queries: int = 12, controls: bool = True) -> dict[str, object]:
    """Run all primary strategies with the same synthetic seed and controls."""
    return {
        name: run_synthetic(seed, strategy=name, window_size=window_size,
                            n_records=n_records, n_queries=n_queries,
                            controls=controls)
        for name in ("full_read", "window", "dynamic_q", "query_value")
    }


# Short aliases are useful in notebooks and preserve the experiment's terms.
Record = MemoryRecord
Probe = Query
run = run_synthetic


__all__ = [
    "Candidate", "MemoryRecord", "Probe", "Query", "Record", "Selection",
    "SyntheticData", "CostLedger", "RecurrentQState", "dynamic_q", "frozenQ", "full_read", "no_memory", "q_only",
    "query_value", "randomQ", "run", "run_suite",
    "run_synthetic", "run_recurrent_q", "run_equal_budget_baseline", "run_recurrent_suite",
    "score_dynamic_q", "score_full_read", "score_query_value",
    "score_window", "select", "synthetic_data", "window",
]
