"""Metrics used by round-two experiment 6.

Definitions are kept explicit because the two error rates are easy to invert
in memory experiments.  A *positive* item is one that should be retrieved.
FFR (false-familiarity rate) is the false-positive rate among negative items,
while FRR (false-rejection rate) is the false-negative rate among positive
items.  Both functions return a proportion in ``[0, 1]``.

Some protocol drafts reuse the same letters for false-forgetting and
false-recovery.  This module freezes the formulas above and exports the full
names ``false_forgetting_rate`` and ``false_restore_rate`` as explicit aliases
for the corresponding rejection and familiarity errors.

EVI follows the usual decision-theoretic definition.  Given a prior over
states, utilities for each action and a conditional signal model, it is the
expected utility after observing the signal minus the best no-signal utility.
``info_cost`` is subtracted after this gross value.  Omitting a signal model
means perfect information, which is useful as an upper-bound check.

For a fixed budget ``B``, :func:`evaluate_budget` reports gross policy value,
cost and ``delta_v``.  The latter is

``mean(policy_value - baseline_value) - cost_penalty * mean(cost)``.

No policy is selected inside this metric.  Callers must provide the selected
items or use :func:`exp06.synthetic.select_top`, which keeps evaluation free
of future outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable


def _values(x: Any, *, name: str) -> list[Any]:
    """Return a one-dimensional list without importing NumPy."""
    if isinstance(x, (str, bytes)):
        raise TypeError(f"{name} must be a one-dimensional sequence")
    try:
        out = list(x)
    except TypeError as exc:
        raise TypeError(f"{name} must be a scalar or one-dimensional sequence") from exc
    return out


def _finite_number(x: Any, *, name: str) -> float:
    try:
        y = float(x)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numbers") from exc
    if not isfinite(y):
        raise ValueError(f"{name} must contain finite numbers")
    return y


@dataclass(frozen=True)
class BinaryRates:
    """Confusion counts and rates for a binary retrieval decision."""

    tp: int
    tn: int
    fp: int
    fn: int

    @property
    def ffr(self) -> float:
        """False-familiarity rate, ``FP / (TN + FP)``."""
        denominator = self.fp + self.tn
        return self.fp / denominator if denominator else 0.0

    @property
    def frr(self) -> float:
        """False-rejection rate, ``FN / (TP + FN)``."""
        denominator = self.fn + self.tp
        return self.fn / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else 0.0

    @property
    def specificity(self) -> float:
        denominator = self.tn + self.fp
        return self.tn / denominator if denominator else 0.0

    @property
    def precision(self) -> float:
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "tp": self.tp, "tn": self.tn, "fp": self.fp, "fn": self.fn,
            "ffr": self.ffr, "frr": self.frr,
            "recall": self.recall, "specificity": self.specificity,
            "precision": self.precision,
        }


def binary_rates(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    *,
    positive: Any = 1,
    zero_division: str = "raise",
) -> BinaryRates:
    """Compute confusion counts for aligned binary labels.

    ``zero_division`` controls a class absent from the sample.  ``"raise"``
    is the default because an undefined FFR/FRR should not silently look like
    a successful policy.  ``"zero"`` is available for aggregation code that
    has already recorded the absent-class count explicitly.
    """
    truth, pred = _values(y_true, name="y_true"), _values(y_pred, name="y_pred")
    if len(truth) != len(pred) or not truth:
        raise ValueError("y_true and y_pred must have the same nonzero length")
    if zero_division not in {"raise", "zero"}:
        raise ValueError("zero_division must be 'raise' or 'zero'")
    positives = negatives = 0
    tp = tn = fp = fn = 0
    for actual, estimate in zip(truth, pred):
        a = actual == positive
        p = estimate == positive
        # Values other than the chosen positive/negative labels are rejected.
        if actual not in (positive, False, 0) and not a:
            raise ValueError("y_true must be binary")
        if estimate not in (positive, False, 0) and not p:
            raise ValueError("y_pred must be binary")
        if a:
            positives += 1
            tp += int(p)
            fn += int(not p)
        else:
            negatives += 1
            fp += int(p)
            tn += int(not p)
    if zero_division == "raise" and (not positives or not negatives):
        raise ValueError("both positive and negative classes are required")
    return BinaryRates(tp=tp, tn=tn, fp=fp, fn=fn)


def false_familiarity_rate(y_true: Iterable[Any], y_pred: Iterable[Any], **kwargs: Any) -> float:
    """Return ``FP / negatives`` for retrieval/familiarity decisions."""
    return binary_rates(y_true, y_pred, **kwargs).ffr


def false_rejection_rate(y_true: Iterable[Any], y_pred: Iterable[Any], **kwargs: Any) -> float:
    """Return ``FN / positives`` for retrieval/familiarity decisions."""
    return binary_rates(y_true, y_pred, **kwargs).frr


def ffr_frr(y_true: Iterable[Any], y_pred: Iterable[Any], **kwargs: Any) -> dict[str, float | int]:
    """Return both error rates and confusion counts in one serializable row."""
    return binary_rates(y_true, y_pred, **kwargs).as_dict()


ffr = false_familiarity_rate
frr = false_rejection_rate
ffr_rate = false_familiarity_rate
frr_rate = false_rejection_rate
# Decision-error aliases used in the protocol's value layer.  A false
# rejection corresponds to forgetting a retrievable item, and a false
# familiarity corresponds to restoring a non-target item.
false_forgetting_rate = false_rejection_rate
false_restore_rate = false_familiarity_rate


def _probabilities(values: Iterable[Any], *, name: str) -> list[float]:
    p = [_finite_number(v, name=name) for v in _values(values, name=name)]
    if not p or any(v < 0 for v in p):
        raise ValueError(f"{name} must be nonnegative and nonempty")
    total = sum(p)
    if total <= 0:
        raise ValueError(f"{name} must have positive mass")
    return [v / total for v in p]


def _utility_matrix(utility: Iterable[Iterable[Any]]) -> list[list[float]]:
    rows = [_values(row, name="utility row") for row in _values(utility, name="utility")]
    if not rows or not rows[0]:
        raise ValueError("utility must be a nonempty state-by-action matrix")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("utility rows must have the same number of actions")
    return [[_finite_number(v, name="utility") for v in row] for row in rows]


def evi_components(
    state_probabilities: Iterable[Any],
    utility: Iterable[Iterable[Any]],
    signal_likelihood: Iterable[Iterable[Any]] | None = None,
    *,
    info_cost: float = 0.0,
) -> dict[str, float]:
    """Return baseline, gross EVI, cost and net EVI.

    ``utility[s][a]`` is utility of action ``a`` in state ``s`` and
    ``signal_likelihood[o][s]`` is ``P(signal=o | state=s)``.  Omitting the
    signal matrix computes the perfect-information upper bound.
    """
    prior = _probabilities(state_probabilities, name="state_probabilities")
    u = _utility_matrix(utility)
    if len(prior) != len(u):
        raise ValueError("state_probabilities and utility have different lengths")
    cost = _finite_number(info_cost, name="info_cost")
    if cost < 0:
        raise ValueError("info_cost must be nonnegative")
    actions = len(u[0])
    baseline_by_action = [sum(prior[s] * u[s][a] for s in range(len(prior))) for a in range(actions)]
    baseline = max(baseline_by_action)
    if signal_likelihood is None:
        informed = sum(prior[s] * max(u[s]) for s in range(len(prior)))
    else:
        likelihood = [_values(row, name="signal_likelihood row")
                      for row in _values(signal_likelihood, name="signal_likelihood")]
        if not likelihood:
            raise ValueError("signal_likelihood must contain at least one signal")
        if any(len(row) != len(prior) for row in likelihood):
            raise ValueError("signal_likelihood must be signal x state")
        likelihood = [[_finite_number(v, name="signal_likelihood") for v in row]
                      for row in likelihood]
        if any(v < 0 for row in likelihood for v in row):
            raise ValueError("signal_likelihood must be nonnegative")
        column_mass = [sum(row[s] for row in likelihood) for s in range(len(prior))]
        if any(v <= 0 for v in column_mass):
            raise ValueError("each state needs positive signal mass")
        likelihood = [[row[s] / column_mass[s] for s in range(len(prior))]
                      for row in likelihood]
        informed = 0.0
        for row in likelihood:
            p_signal = sum(prior[s] * row[s] for s in range(len(prior)))
            if p_signal <= 0:
                continue
            posterior = [prior[s] * row[s] / p_signal for s in range(len(prior))]
            informed += p_signal * max(
                sum(posterior[s] * u[s][a] for s in range(len(prior)))
                for a in range(actions)
            )
    gross = informed - baseline
    return {"baseline": baseline, "informed": informed, "gross_evi": gross,
            "info_cost": cost, "net_evi": gross - cost}


def expected_value_of_information(
    state_probabilities: Iterable[Any],
    utility: Iterable[Iterable[Any]],
    signal_likelihood: Iterable[Iterable[Any]] | None = None,
    *,
    info_cost: float = 0.0,
) -> float:
    """Return net EVI after subtracting ``info_cost``."""
    return evi_components(state_probabilities, utility, signal_likelihood,
                          info_cost=info_cost)["net_evi"]


evi = expected_value_of_information


def _broadcast(value: Any, n: int, *, name: str) -> list[float]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be numeric")
    try:
        seq = list(value)
    except TypeError:
        return [_finite_number(value, name=name)] * n
    if len(seq) != n:
        raise ValueError(f"{name} must have length {n}")
    return [_finite_number(v, name=name) for v in seq]


def net_benefit(
    policy_value: Iterable[Any],
    baseline_value: Iterable[Any] | Any = 0.0,
    *,
    cost: Iterable[Any] | Any = 0.0,
    cost_penalty: float = 1.0,
    selected: Iterable[Any] | None = None,
    normalize: bool = True,
) -> float:
    """Compute cost-aware incremental value ``ΔV(B)``.

    ``policy_value`` and ``baseline_value`` are paired per-item utilities.
    ``selected`` can mask a larger candidate pool.  The cost is multiplied by
    ``cost_penalty`` before being subtracted.  With ``normalize=True`` the
    result is per selected item.
    """
    p = [_finite_number(v, name="policy_value") for v in _values(policy_value, name="policy_value")]
    if not p:
        raise ValueError("policy_value must be nonempty")
    n = len(p)
    b = _broadcast(baseline_value, n, name="baseline_value")
    c = _broadcast(cost, n, name="cost")
    if any(v < 0 for v in c):
        raise ValueError("cost must be nonnegative")
    penalty = _finite_number(cost_penalty, name="cost_penalty")
    if penalty < 0:
        raise ValueError("cost_penalty must be nonnegative")
    if selected is None:
        mask = [True] * n
    else:
        mask = _values(selected, name="selected")
        if len(mask) != n:
            raise ValueError("selected must have the same length as policy_value")
        mask = [bool(v) for v in mask]
    indices = [i for i, use in enumerate(mask) if use]
    if not indices:
        raise ValueError("selected must contain at least one item")
    total = sum((p[i] - b[i]) - penalty * c[i] for i in indices)
    return total / len(indices) if normalize else total


delta_v = net_benefit


def evaluate_budget(
    policy_value: Iterable[Any],
    baseline_value: Iterable[Any] | Any,
    cost: Iterable[Any] | Any,
    budget: int | None = None,
    *,
    cost_penalty: float = 1.0,
    scores: Iterable[Any] | None = None,
) -> dict[str, float | int | list[int]]:
    """Evaluate the first ``B`` candidates in a frozen policy ranking.

    ``scores`` supplies the ranking score and may differ from realized value.
    This makes surprise-based selection evaluable without peeking at outcomes.
    """
    values = _values(policy_value, name="policy_value")
    n = len(values)
    if n == 0:
        raise ValueError("policy_value must be nonempty")
    if budget is None:
        budget = n
    if type(budget) is not int or not 0 < budget <= n:
        raise ValueError("budget must be an integer in [1, len(policy_value)]")
    rank = _broadcast(scores if scores is not None else values, n, name="scores")
    order = sorted(range(n), key=lambda i: (-rank[i], i))[:budget]
    baseline = _broadcast(baseline_value, n, name="baseline_value")
    costs = _broadcast(cost, n, name="cost")
    if any(value < 0 for value in costs):
        raise ValueError("cost must be nonnegative")
    selected_values = [float(values[i]) for i in order]
    selected_baseline = [baseline[i] for i in order]
    selected_costs = [costs[i] for i in order]
    gross = sum(float(values[i]) - baseline[i] for i in order) / budget
    mean_cost = sum(selected_costs) / budget
    net = net_benefit(selected_values, selected_baseline, cost=selected_costs,
                      cost_penalty=cost_penalty)
    return {"budget": budget, "indices": order, "gross_delta_v": gross,
            "mean_cost": mean_cost, "cost_penalty": float(cost_penalty),
            "net_delta_v": net}


