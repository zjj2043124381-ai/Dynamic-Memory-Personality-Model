"""Predict critical-lure errors on a new list using only earlier whole tests."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .negotiation import predict


DELAYS = (0, 3, 9, 27)
SLOTS = (1, 3, 2, 2)
SEED = 20261220
SHA256 = "1102dd349b7f319cb77e967649517fe15055ca3a17c6f8ae38aa821f012b8d25"


def counts(stream):
    """Reduce each simultaneous response screen to its list index and four counts."""
    reader = csv.DictReader(stream, delimiter=";")
    keys = {"participant_id", "trial_number", "retention_interval", "critical_item",
            "type_of_item", "response", "item_id"}
    if not keys.issubset(reader.fieldnames or ()):
        raise ValueError("expected Campoy v4 columns")
    panels = defaultdict(dict)
    for r in reader:
        person = r["participant_id"]
        index = int(r["trial_number"])-5
        lag = int(r["retention_interval"])
        name = r["critical_item"]
        if not person or not name or not 0 <= index < 20 or lag not in DELAYS:
            raise ValueError("invalid screen")
        trials = panels[person]
        trial = trials.setdefault(index, (lag, name, {}))
        kind, y = int(r["type_of_item"]), int(r["response"])
        item = r["item_id"]
        if trial[:2] != (lag, name) or not item or item in trial[2]:
            raise ValueError("inconsistent screen or repeated item")
        if not 1 <= kind <= 4 or y not in (0, 1):
            raise ValueError("invalid item or response")
        trial[2][item] = kind, y

    items = sorted({name for trials in panels.values() for _, name, _ in trials.values()})
    if len(items) != 20:
        raise ValueError("need exactly twenty list families")
    data = np.full((len(panels), 5, 4, 5), -1, dtype=int)
    for i, p in enumerate(sorted(panels)):
        if len({v[1] for v in panels[p].values()}) != 20:
            raise ValueError("each person must see each list once")
        for index, (lag, name, answers) in panels[p].items():
            row = data[i, index//4, DELAYS.index(lag)]
            if row[0] >= 0:
                raise ValueError("a block repeats the same delay")
            totals = Counter(t for t, _ in answers.values())
            if tuple(totals[t] for t in range(1, 5)) != SLOTS:
                raise ValueError("expected a complete eight-item screen")
            row[0], row[1:] = items.index(name), 0
            for t, y in answers.values():
                row[t] += y
    return data


def load(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("expected v4 source_data_UTF8.csv")
    return counts(io.StringIO(raw.decode("utf-8-sig"), newline=""))


class Examples(NamedTuple):
    x: dict
    y: np.ndarray
    person: np.ndarray
    block: np.ndarray
    lists: np.ndarray
    history: np.ndarray


def examples(data):
    """Predict each of the last three blocks from just the two preceding blocks."""
    n = len(data)
    if data.shape != (n, 5, 4, 5) or n < 5:
        raise ValueError("expected five balanced blocks per participant")
    if not np.array_equal(np.sort(data[..., 0].reshape(n, -1), axis=1),
                          np.tile(np.arange(20), (n, 1))):
        raise ValueError("each list must occur once per person")
    if not np.isin(data, np.arange(20)).all() or np.any(data[..., 1:] > SLOTS):
        raise ValueError("invalid response counts")
    person, b, lag = np.indices((n, 3, 4)).reshape(3, -1)
    prior = data[person[:, None], b[:, None]+np.arange(2)]
    target = data[person, b+2, lag]
    history = prior[..., 0].reshape(len(b), 8)
    lists, y = target[:, 0], target[:, 1]
    rates = prior[..., 1:]/SLOTS
    means = rates.mean(axis=(1, 2))
    bias = means @ np.array(SLOTS)
    local = rates.mean(axis=1)[np.arange(len(b)), lag] - means
    change = (rates[:, 1]-rates[:, 0]).mean(axis=1)
    cue = np.column_stack((np.eye(4)[lag], np.eye(20)[lists]))
    false = np.column_stack((cue, means[:, [0, 2, 3]]))
    full = np.column_stack((false, means[:, 1]))
    designs = dict(context=cue, hits=np.column_stack((cue, means[:, 1])),
                   errors=false, joint=full, total=np.column_stack((false, bias)),
                   matched=np.column_stack((full, local)), recent=np.column_stack((full, change)))
    return Examples(designs, y, person, b+2, lists, history)


def splits(ex, hold_list=False):
    """Filter each training example by its entire nine-screen support."""
    for f in range(5):
        train = (ex.person % 5 != f) & (ex.block < 4)
        test = (ex.person % 5 == f) & (ex.block == 4)
        if not hold_list:
            yield train, test
        else:
            for k in np.unique(ex.lists[test]):
                safe = (ex.lists != k) & ~(ex.history == k).any(axis=1)
                yield train & safe, test & (ex.lists == k)


def losses(ex, hold_list=False, models=None):
    """One prediction per held-out screen. No current response is a feature."""
    names = list(ex.x) if models is None else models
    answer = {name: np.full(len(ex.y), np.nan) for name in names}
    seen = np.zeros(len(ex.y), bool)
    for train, test in splits(ex, hold_list):
        if seen[test].any() or not train.any():
            raise ValueError("overlap or no training examples")
        seen[test] = True
        for name in names:
            z = predict(ex.x[name], ex.y, train, test, penalty=20)
            answer[name][test] = np.logaddexp(0., (1-2*ex.y[test])*z)
    if not np.array_equal(seen, ex.block == 4):
        raise ValueError("incomplete final block")
    return {name: a[seen].reshape(-1, 4) for name, a in answer.items()}


def summary(logloss):
    delta = logloss["errors"]-logloss["joint"]
    return dict(means={name: float(v.mean()) for name, v in logloss.items()},
                gain=float(delta.mean()), median=float(np.median(delta.mean(axis=1))),
                by_delay=delta.mean(axis=0).tolist(), positive=int((delta.mean(axis=1) > 0).sum()))


def refit(data, draws, seed=SEED):
    """Resample people inside each fold. Copies stay on the same side of every fit."""
    rng = np.random.default_rng(seed)
    groups = [np.arange(k, len(data), 5) for k in range(5)]
    values = []
    for _ in range(draws):
        idx = np.empty(len(data), int)
        for group in groups:
            idx[group] = rng.choice(group, size=len(group), replace=True)
        scores = losses(examples(data[idx]), models=("errors", "joint", "context", "matched", "recent"))
        values.append([(scores[left]-scores[right]).mean() for left, right in CONTRASTS])
    return {left+"-"+right: np.quantile(v, [.025, .975]).tolist()
            for (left, right), v in zip(CONTRASTS, np.array(values).T)}


CONTRASTS = (("errors", "joint"), ("context", "errors"), ("joint", "matched"), ("joint", "recent"))


def description(data):
    """Raw endorsement rates and paired signs, without a shared subtractive baseline."""
    prob = data[..., 1:]/SLOTS
    person = prob.mean(axis=1)
    old_loss = person[:, 0, 1]-person[:, 3, 1]
    lure_gain = person[:, 3, 0]-person[:, 0, 0]
    # Count signs using integers so equality is not affected by rounding.
    total = data[..., 1:].astype(int).sum(axis=1)
    a = np.sign(total[:, 0, 1]-total[:, 3, 1])
    b = np.sign(total[:, 3, 0]-total[:, 0, 0])
    table = np.zeros((3, 3), dtype=int)
    np.add.at(table, (a+1, b+1), 1)
    return dict(rates=person.mean(axis=0).tolist(), signs=table.tolist(),
                hit_drop=float(old_loss.mean()), lure_rise=float(lure_gain.mean()))


def study(data, draws=0):
    if type(draws) is not int or draws < 0 or draws == 1:
        raise ValueError("draws must be zero or an integer above one")
    ex = examples(data)
    result = dict(people=len(data), trials=len(data)*20, test=len(data)*4,
                  test_positive=int(ex.y[ex.block == 4].sum()), descriptive=description(data),
                  main=summary(losses(ex)), new_list=summary(losses(ex, hold_list=True)))
    if draws:
        result.update(draws=draws, intervals=refit(data, draws))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--bootstrap", type=int, default=0, help="refit after resampling people")
    args = parser.parse_args()
    try:
        print(json.dumps(study(load(args.csv), args.bootstrap), indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
