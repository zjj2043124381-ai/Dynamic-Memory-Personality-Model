"""Exploratory R48 engineering comparison, separate from the locked tariff.

All arms use the original predictor on one query per account/day/topic. Its
native trace and the cost of building, expanding and scoring the lookup are
included in each timed worker. Context batches are never collapsed.
"""
import json
from pathlib import Path
import sys

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.safe_strength import NEW, predict as original

ARMS = ("switch", "person48", "tuned", "step90", "equal", "fixed90", "q", "window", "adaptive")
GATE = ARMS[1:]
RECEIPT = "a7c2d7ab37647e935e524edbb6aa977e48cd2df5fe65db807e161602b976621d"


def predict(history, arm, fit, *, trace=None):
    """Forecast once per distinct topic within a day and expand in input order.

    The original trace API also computes a reduced loss. Its dummy labels
    are constant and that loss is discarded. Only the expanded predictions
    are scored. This adapter is restricted to policies where same-day target
    labels and multiplicities cannot change the state or the forecast.
    """
    if arm not in ARMS:
        raise ValueError("unsupported cache arm")
    return _reuse(history, arm, fit, original, arm in NEW, trace)


def _reuse(history, arm, fit, original, modern, trace):
    """Shared same-day reuse adapter. Modern predictors have float traces."""
    days = []

    def unique():
        for targets, context in history:
            if targets:
                keys = dict.fromkeys(k for k, _ in targets)
                days.append((targets, keys))
                yield [(k, 0) for k in keys], context
            else:
                yield (), context

    compact = []
    original(unique(), arm, fit, trace=compact)
    loss = 0.
    for (targets, keys), detail in zip(days, compact, strict=True):
        by_topic = dict(zip(keys, detail, strict=True))
        if trace is not None:
            trace.append([by_topic[k] for k, _ in targets])
        # Preserve the two locked summation orders. Python 3.12 sum() and
        # repeated += need not agree bit-for-bit. Legacy step90 emits floats,
        # while other legacy traces carry (p, support, local support, w).
        if modern:
            errors = sum((by_topic[k]-y)**2 for k, y in targets)
        else:
            errors = 0.
            if arm == "step90":
                for k, y in targets:
                    errors += (by_topic[k]-y)**2
            else:
                for k, y in targets:
                    errors += (by_topic[k][0]-y)**2
        loss += errors/len(targets)
    return loss/len(days)


def _replay(histories, model, expected):
    """Verify each time-ordered trace and the encoded vector for each arm."""
    scores = {arm: [] for arm in ARMS}
    accounts = days = targets = unique_topics = 0
    for history in histories:
        accounts += 1
        for items, _ in history:
            if items:
                days += 1
                targets += len(items)
                unique_topics += len({k for k, _ in items})
        for arm in ARMS:
            raw, reduced = [], []
            ref = original(history, arm, model, trace=raw)
            candidate = predict(history, arm, model, trace=reduced)
            if raw != reduced or candidate != ref:
                raise ValueError(f"cached trace or score changed for {arm}")
            scores[arm].append(candidate)
    hashes = {k: digest(encode(v)) for k, v in scores.items()}
    if not accounts or hashes != expected:
        raise ValueError("cached scores differ from the recorded vectors")
    return dict(status="PARTIAL", release="BLOCKED", scores=hashes, accounts=accounts,
                days=days, targets=targets, unique_topics=unique_topics,
                avoided_queries=targets-unique_topics)


def preflight(folder):
    """Run outside the meter before starting any new timed worker."""
    from . import cost

    raw = Path(__file__).with_name("budget.json").read_bytes().replace(b"\r\n", b"\n")
    if digest(raw) != RECEIPT:
        raise ValueError("wrong R48 budget receipt")
    old = json.loads(raw)
    meta = cost.validate(folder)
    model = cost.fit(folder)
    if (old["protocol"] != cost.LOCK or meta != old["manifest"] or
            digest(encode(model)) != old["model"]):
        raise ValueError("changed lock, packet or model")
    expected = {k: old["scores"][k] for k in ARMS}
    check = _replay(cost.histories(folder), model, expected)
    counts = (sum(meta["flow"][k] for k in "AB"),
              sum(meta["support"][k]["days"] for k in "AB"),
              sum(meta["support"][k]["steps"] for k in "AB"))
    if ((check["accounts"], check["days"], check["targets"]) != counts
            or cost.validate(folder) != meta):
        raise ValueError("incomplete or changed preflight packet")
    return dict(check, receipt=RECEIPT, model=old["model"])


def worker(folder, phase, arm, target):
    """Forward to the same worker and output format as the locked arms."""
    if phase not in ("serve", "full") or arm not in ARMS:
        raise ValueError("invalid cache comparison")
    from . import cost
    cost.worker(folder, phase, arm, target, predict=predict)


if __name__ == "__main__":
    worker(*sys.argv[1:])
