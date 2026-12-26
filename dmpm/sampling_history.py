"""Online prediction of the first sampling key in Kaanders et al., experiment 1.

A target is the side of the first key *after* the initial decision. The
corresponding key cannot enter history until after its forecast. Outcomes
from earlier test trials become available sequentially. The unit of
uncertainty is a person, never a trial or a memory trace.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .memory import _unit
from .plasticity import Episode, Rule, State, Trace
from .seeking import _key, estimate

MODES = ("append", "direct", "monotone", "full")


@dataclass(frozen=True)
class Trial:
    person: str
    number: int
    initial: str
    confidence: float
    key: str | None

    def __post_init__(self):
        if not self.person or type(self.number) is not int or self.number <= 0:
            raise ValueError("bad person or trial")
        if self.initial not in ("left", "right") or self.key not in ("left", "right", None):
            raise ValueError("bad side")
        _unit(self.confidence, "first confidence")


def read_trials(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            t = int(row["Trial"])
            if (t - 1) // 25 + 1 != int(row["Block"]):
                raise ValueError("unexpected trial/block order")
            yield Trial(row["Participant"], t, row["Response1"], float(row["Conf1"]),
                        _key(row["CipResponse"]))


def person_features(trials, window=12):
    """Return person, time, pre-key features and label in chronological order."""
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")
    data = sorted(trials, key=lambda t: t.number)
    if not data:
        raise ValueError("empty subject")
    person = data[0].person
    models = {m: State(person) for m in MODES}
    rules = {m: Rule(mode=m) for m in MODES}
    seen = left = 0
    previous = smooth = 0.0
    context = {"left": [0, 0], "right": [0, 0]}
    prev_t = 0
    for t in data:
        if t.person != person or t.number <= prev_t:
            raise ValueError("mixed histories or duplicate trial")
        prev_t = t.number
        if t.key is None:
            continue  # The target is conditional on a valid first sampling key.
        side = 1.0 if t.initial == "left" else -1.0
        cues = (t.initial, "higher" if t.confidence >= 0.5 else "lower")
        y, n = context[t.initial]
        # Intercept, initial choice and confidence, then simple strong history.
        x = [1.0, side, t.confidence, side * t.confidence,
             (left + 1) / (seen + 2), (y + 1) / (n + 2), previous, smooth]
        x.extend(models[m].read(cues, t.number).evidence for m in MODES)
        key_left = int(t.key == "left")
        yield person, t.number, tuple(x), key_left
        seen += 1
        left += key_left
        context[t.initial] = [y + key_left, n + 1]
        previous = 2 * key_left - 1
        smooth = 0.75 * smooth + 0.25 * previous
        event = Episode(person, str(t.number), t.number, t.number, cues, previous)
        for m, state in models.items():
            if m == "append":
                current = state.traces + (Trace(event, event.initial),)
            else:
                current = state.observe((event,), rules[m]).traces
            # Traces are normally key-sorted. Retain the latest by trial time.
            latest = sorted(current, key=lambda a: a.event.available)[-window:]
            models[m] = State(person, tuple(latest))


def _loss(train, test, cols, ridge=1.0):
    """Fixed L2 penalty on training-standardized slopes, unpenalized intercept."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    x, y = train
    z, target = test
    if not 0 < y.sum() < len(y):
        raise ValueError("training requires both key sides")
    x, z = x[:, cols].copy(), z[:, cols].copy()
    mu = x[:, 1:].mean(axis=0)
    scale = x[:, 1:].std(axis=0)
    scale[scale < 1e-12] = 1
    x[:, 1:] = (x[:, 1:] - mu) / scale
    z[:, 1:] = (z[:, 1:] - mu) / scale

    def objective(beta):
        logits = x @ beta
        cost = np.logaddexp(0.0, (1 - 2 * y) * logits).sum()
        penalty = beta.copy()
        penalty[0] = 0
        grad = x.T @ (expit(logits) - y) + ridge * penalty
        return (cost + 0.5 * ridge * (penalty @ penalty)) / len(y), grad / len(y)

    fit = minimize(objective, np.zeros(len(cols)), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 500, "maxls": 60})
    if not fit.success or not np.max(np.abs(fit.jac)) < 1e-6:
        raise ArithmeticError(f"{fit.message} / gradient={np.max(np.abs(fit.jac))}")
    logits = z @ fit.x
    return np.logaddexp(0.0, (1 - 2 * target) * logits)


def study(trials, cutoff=150, window=12, draws=1999, seed=1226):
    import numpy as np

    by_person = defaultdict(list)
    for event in trials:
        by_person[event.person].append(event)
    if len(by_person) < 2:
        raise ValueError("need multiple participants")
    rows = [r for p in sorted(by_person) for r in person_features(by_person[p], window)]
    if not rows:
        raise ValueError("no key responses")
    person, time, x, y = (np.asarray(a) for a in zip(*rows))
    train, test = time <= cutoff, time > cutoff
    if any(not np.any(mask & (person == p)) for mask in (train, test) for p in by_person):
        raise ValueError("every subject must have train and test keys")
    scores = {"train": int(train.sum()), "test": int(test.sum()), "people": len(by_person),
              "cutoff": cutoff, "window": window, "draws": draws, "seed": seed}
    base = list(range(8))
    columns = {"current": base[:4], "side_rate": base[:5], "history": base,
               **{m: base + [8 + j] for j, m in enumerate(MODES)}}
    for leave_out in (False, True):
        losses = {}
        for name, cols in columns.items():
            if not leave_out:
                v = _loss((x[train], y[train]), (x[test], y[test]), cols)
                means = [v[person[test] == p].mean() for p in sorted(by_person)]
            else:
                means = []
                for p in sorted(by_person):
                    tr, te = train & (person != p), test & (person == p)
                    means.append(_loss((x[tr], y[tr]), (x[te], y[te]), cols).mean())
            losses[name] = np.array(means)
        comparisons = {}
        for a, b in (("current", "history"), ("side_rate", "history"),
                     ("history", "full"), ("append", "full"),
                     ("direct", "full"), ("monotone", "full")):
            comparisons[a + "_minus_" + b] = estimate((losses[a] - losses[b]).tolist(), draws, seed)
        scores["other_people_fit" if leave_out else "time"] = {
            "person_mean_nll": {k: float(v.mean()) for k, v in losses.items()},
            "differences": comparisons,
        }
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--cutoff", type=int, default=150)
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--bootstrap", type=int, default=1999)
    p.add_argument("--seed", type=int, default=1226)
    a = p.parse_args()
    print(json.dumps(study(read_trials(a.csv), a.cutoff, a.window, a.bootstrap, a.seed),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
