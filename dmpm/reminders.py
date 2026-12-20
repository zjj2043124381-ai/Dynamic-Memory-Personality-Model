"""Condition on recognized probes and predict the next three-way choice."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .contacts import fit, log_prob


MATRICES = {"fa45f7cf2fd32304f6a35176f19da27f215a96bd": "2025-05-12",
            "1a1f1774ba503625c81d20480f25a641ae59b893": "2025-07-29"}
FIELDS = ("choice", "identity", "reward_1", "reward_2", "reward_3",
          "probed_identity", "probed_reward", "context_rwd")
SEED = 20261220


def records(stream):
    """Strip age, remap people in first-appearance order and check the three alternatives per choice."""
    reader = csv.DictReader(stream)
    needed = ("participant_id", "option", "trial_n", *FIELDS)
    if not all((reader.fieldnames or []).count(k) == 1 for k in needed):
        raise ValueError("unrecognized matrix header")
    people, events = {}, {}
    for line in reader:
        label = line["participant_id"]
        person = people.setdefault(label, len(people))
        number = float(line["trial_n"].replace("_", ""))
        option = float(line["option"])
        if not label or not number.is_integer() or option not in (1, 2, 3):
            raise ValueError("bad trial or option")
        # The author's long matrix joins participant and the three-digit task index.
        t = int(number) % 1000
        if not 240 <= t < 480:
            raise ValueError("expected a test-phase event")
        values = tuple(float(line[k]) for k in FIELDS)
        event = events.setdefault((person, t), {})
        prior, n = event.get(option, (values, 0))
        if prior != values:
            raise ValueError("inconsistent duplicate")
        event[option] = (values, n+1)
    out = []
    for (person, t), event in sorted(events.items()):
        times = {n for _, n in event.values()}
        if len(event) != 3 or len(times) != 1:
            raise ValueError("expected all three options with equal multiplicity")
        out.append((person, t, times.pop(), np.array([event[k][0] for k in (1, 2, 3)])))
    return out


def read(path):
    data = Path(path).read_bytes()
    oid = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
    if oid not in MATRICES:
        raise ValueError("use the pinned May or July long matrix without changing line endings")
    return MATRICES[oid], records(io.StringIO(data.decode("utf-8-sig"), newline=""))


class Probe(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    person: np.ndarray
    time: np.ndarray
    copies: np.ndarray
    source: np.ndarray


def examples(events):
    """Only past responses enter the choice history. A zero probe is not a control."""
    out = []
    prior = None
    options = np.eye(3)
    for person, t, copies, m in events:
        if prior is not None and (person, t) <= prior:
            raise ValueError("expected each person's distinct events in order")
        if prior is None or person != prior[0]:
            history, total, previous = [], np.zeros(3), np.zeros(3)
        prior = person, t
        if m.shape != (3, 8) or not np.isfinite(m).all() or np.any(abs(m) > 1):
            raise ValueError("invalid matrix row")
        if (not np.isin(m[:, 0], [0, 1]).all() or m[:, 0].sum() != 1
                or not np.isin(m[:, 1:7], [-1, 0, 1]).all()):
            raise ValueError("expected one response and signed predictors")
        target = int(m[:, 0].argmax())
        if m[:, 5].any():
            selected = int(m[:, 5].argmax())
            if (not np.array_equal(m[:, 5], 2*options[selected]-1)
                    or abs(m[selected, 6]) != 1
                    or not np.array_equal(m[:, 6], m[selected, 6]*m[:, 5])):
                raise ValueError("ambiguous probe")
            recent = np.bincount(history[-8:], minlength=3)
            last = options[history[-1]] if history else np.zeros(3)
            freq = (total+1)/(len(history)+3)
            baseline = np.column_stack((options, m[:, 1:5], last, recent, freq))
            # Only compare the two options not selected on the reminded trial.
            others = m[:, 7].copy()
            others[selected] = others[np.arange(3) != selected].mean()
            x = np.column_stack((baseline, m[:, 5:8], previous, others))
            out.append((x, target, person, t, copies, selected))
            previous = m[:, 7].copy()
        elif np.any(m[:, 6:]):
            raise ValueError("memory values without a coded probe")
        history.append(target)
        total[target] += 1
    if not out:
        raise ValueError("no recognized probes")
    return Probe(*(np.array(field) for field in zip(*out)))


COLUMNS = {"recent": list(range(10)), "episode": list(range(12)),
           "context": [*range(10), 12], "both": list(range(13)),
           "previous": [*range(12), 13], "others": [*range(12), 14]}


def splits(d, omit_repeated=False):
    include = np.ones(len(d.y), bool)
    if omit_repeated:
        include &= ~np.isin(d.person, d.person[d.copies > 1])
    for f in range(5):
        train = np.flatnonzero(include & (d.time < 400) & (d.person % 5 != f))
        test = np.flatnonzero(include & (d.time >= 400) & (d.person % 5 == f))
        if len(test):
            if not len(train):
                raise ValueError("empty training fold")
            yield train, test


def _loss(x, y, train, test, names):
    logs = {}
    for name in names:
        cols = COLUMNS[name]
        a = x[train][:, :, cols]
        b = x[test][:, :, cols]
        w = fit(a, y[train], penalty=20)
        logs[name] = -log_prob(b@w)[np.arange(len(test)), y[test]]
    return logs


def scores(d, policy="once"):
    if policy not in ("once", "weighted", "drop"):
        raise ValueError("unknown duplicate policy")
    results = {name: np.full(len(d.y), np.nan) for name in COLUMNS}
    for train, test in splits(d, policy == "drop"):
        if policy == "weighted":
            train = np.repeat(train, d.copies[train])
        for name, v in _loss(d.x, d.y, train, test, COLUMNS).items():
            results[name][test] = v
    included = np.isfinite(results["both"])
    if not included.any():
        raise ValueError("no held-out predictions")
    people, idx = np.unique(d.person[included], return_inverse=True)
    n = np.bincount(idx)
    avgs = {name: np.bincount(idx, weights=z[included])/n for name, z in results.items()}
    delta = avgs["episode"]-avgs["both"]
    by_event = results["episode"][included]-results["both"][included]
    weight = d.copies[included] if policy == "weighted" else None
    return dict(people=len(people), test=int(included.sum()),
                loss={name: float(v.mean()) for name, v in avgs.items()},
                context_gain=float(delta.mean()), positive=int((delta > 0).sum()),
                median=float(np.median(delta)), by_event=float(np.average(by_event, weights=weight)))


def resample(d, rounds):
    """Refit after drawing people, retaining their original folds and all their trials."""
    people = np.unique(d.person)
    groups = [people[people % 5 == j] for j in range(5)]
    cuts = list(splits(d))
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(rounds):
        draw = np.concatenate([rng.choice(group, len(group)) for group in groups])
        w = np.bincount(draw, minlength=int(people.max())+1)
        per = np.zeros((len(w), 3))
        for first, test in cuts:
            train = np.repeat(first, w[d.person[first]])
            model = _loss(d.x, d.y, train, test, ("recent", "episode", "both", "others"))
            subset, row = np.unique(d.person[test], return_inverse=True)
            for j, (a, b) in enumerate((("episode", "both"), ("recent", "episode"),
                                        ("episode", "others"))):
                per[subset, j] = np.bincount(row, weights=model[a]-model[b])/np.bincount(row)
        values.append(per[draw].mean(axis=0))
    return np.array(values)


def compare(a, b):
    """Check that analyzed events and the seven noncontext columns match."""
    if len(a) != len(b):
        raise ValueError("different event counts")
    cells = changed = 0
    for left, right in zip(a, b):
        if left[:3] != right[:3] or not np.array_equal(left[3][:, :7], right[3][:, :7]):
            raise ValueError("versions differ beyond context values")
        n = int(np.count_nonzero(left[3][:, 7] != right[3][:, 7]))
        cells += n
        changed += int(n > 0)
    return dict(changed_events=changed, changed_cells=cells)


def study(events, rounds=0):
    if type(rounds) is not int or rounds < 0 or rounds == 1:
        raise ValueError("bootstrap count must be zero or an integer above one")
    d = examples(events)
    i = np.arange(len(d.y))
    opposite = d.x[i, d.source, 12]*d.x[i, d.source, 11] == -1
    result = dict(events=len(events), early=sum(t < 400 for _, t, _, _ in events),
                  repeated=sum(n-1 for _, _, n, _ in events),
                  people_repeated=len({p for p, _, n, _ in events if n > 1}),
                  probes_repeated=int(np.sum(d.copies-1)),
                  probes=len(d.y), opposite_endpoint=int(opposite.sum()),
                  main=scores(d), repeated_weight=scores(d, "weighted"), omitted=scores(d, "drop"))
    if rounds:
        if set(d.person[d.time >= 400]) != set(d.person):
            raise ValueError("each sampled learner needs held-out choices")
        ci = np.quantile(resample(d, rounds), [.025, .975], axis=0).T
        result.update(rounds=rounds, intervals=dict(zip(("context", "episode", "others"), ci.tolist())))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--compare", type=Path, help="also check inputs against the other matrix")
    parser.add_argument("--bootstrap", type=int, default=0)
    args = parser.parse_args()
    try:
        release, rows = read(args.matrix)
        result = dict(version=release)
        if args.compare:
            other, second = read(args.compare)
            if other == release:
                raise ValueError("expected two different releases")
            result["comparison"] = compare(rows, second)
        result.update(study(rows, args.bootstrap))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, csv.Error, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
