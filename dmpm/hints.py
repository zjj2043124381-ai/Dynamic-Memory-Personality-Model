"""Forecast a hint as the first action, conditional on a recorded eligible problem."""

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .negotiation import predict


SHA256 = "162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da"
REQUIRED = ("order_id", "user_id", "school_id", "assignment_id", "answer_type",
            "original", "tutor_mode", "hint_total", "first_action")
TYPES = ("choose_1", "algebra", "fill_in", "open_response")
DISCOUNT = tuple(2**(-1/h) for h in (4, 16))
SEED = 20261220


class Trial(NamedTuple):
    order: int
    person: int
    school: int
    assignment: int
    kind: str
    available: int
    action: int


def records(stream, omit=369):
    """Drop the inspected prefix in file order, then sort by global log order."""
    counts, data = Counter(), []
    reader = csv.DictReader(stream)
    if omit < 0 or not all((reader.fieldnames or []).count(k) == 1 for k in REQUIRED):
        raise ValueError("expected the corrected, collapsed Skill Builder CSV")
    for i, r in enumerate(reader):
        counts["total"] += 1
        if i < omit:
            counts["preview"] += 1
        elif r["original"] != "1" or r["tutor_mode"].lower() != "tutor":
            counts["mode"] += 1
        elif not r["hint_total"].isdigit() or int(r["hint_total"]) == 0:
            counts["unavailable"] += 1
        elif r["first_action"] not in ("0", "1"):
            counts["other_action"] += 1
        elif not all(r[k].lstrip("-").isdigit() for k in REQUIRED[:4]):
            counts["missing_key"] += 1
        else:
            data.append(Trial(int(r["order_id"]), int(r["user_id"]), int(r["school_id"]),
                              int(r["assignment_id"]), r["answer_type"].lower(),
                              int(r["hint_total"]), int(r["first_action"])))
    times = Counter(d.order for d in data)
    rows = sorted((d for d in data if times[d.order] == 1), key=lambda d: d.order)
    counts.update(ambiguous=len(data)-len(rows), included=len(rows))
    return rows, dict(counts)


def read(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected file checksum, use the pinned corrected release")
    return records(io.TextIOWrapper(io.BytesIO(raw), encoding="latin1", newline=""))


class History:
    """Each list starts at the empty prefix. Step one is the most recent action."""

    def __init__(self):
        self.actions = []
        self.count = [0]
        self.decay = [[0.] for _ in DISCOUNT]
        self.assignments = {}
        self.previous = None

    def add(self, d):
        self.actions.append(d.action)
        self.count.append(self.count[-1] + d.action)
        for q, acc in zip(DISCOUNT, self.decay):
            acc.append(d.action + q*acc[-1])
        n, hits = self.assignments.get(d.assignment, (0, 0))
        self.assignments[d.assignment] = n+1, hits+d.action
        self.previous = d.assignment

    def residual(self, j):
        """Weighted deviation from the permutation mean within each older band."""
        n, q = len(self.actions), DISCOUNT[j]
        acc = self.decay[j]
        residual = mass = 0.
        for left, right in ((4, 8), (8, 24), (24, n)):
            hi, lo = n-left, max(0, n-right)
            if hi <= lo:
                continue
            a = q**left
            b = q**(hi-lo)
            part = a*(1-b)/(1-q)
            total = a*(acc[hi] - b*acc[lo])
            residual += total - part*(self.count[hi]-self.count[lo])/(hi-lo)
            mass += part
        return residual/(1+mass)

    def features(self, d):
        n = len(self.actions)
        total = self.count[n]
        seen, hits = self.assignments.get(d.assignment, (0, 0))
        last = self.actions[-4:][::-1]
        last.extend([0]*(4-len(last)))
        known = [d.kind == name for name in TYPES]
        return [*last, total, total-self.count[max(0, n-8)], total-self.count[max(0, n-24)],
                math.log1p(n), (1+total)/(n+2), math.log1p(d.available), *known,
                self.previous == d.assignment, math.log1p(seen), (1+hits)/(seen+2),
                self.residual(0), self.residual(1)]


class Batch(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    person: np.ndarray
    school: np.ndarray
    stage: np.ndarray
    prior: np.ndarray


def design(rows, freeze=False):
    """Rank cuts use eligible log order only. No held-out label enters its own row."""
    n = len(rows)
    if not n or any(rows[i-1].order >= rows[i].order for i in range(1, n)):
        raise ValueError("expected unique, increasing events")
    stage = np.zeros(n, dtype=int)
    stage[n*3//5:] = 1
    stage[n*3//4:] = 2
    state = defaultdict(History)
    x = np.empty((n, 19))
    prior = np.empty(n, dtype=int)
    for i, d in enumerate(rows):
        h = state[d.person]
        x[i], prior[i] = h.features(d), len(h.actions)
        if not freeze or stage[i] < 2:
            h.add(d)
    return Batch(x, np.array([d.action for d in rows]), np.array([d.person for d in rows]),
                 np.array([d.school for d in rows]), stage, prior)


def _fold(k):
    raw = f"{SEED}/{k}".encode()
    return int(hashlib.sha256(raw).hexdigest(), 16) % 5


def splits(b, school=False):
    """For the school audit, omit all multi-school learners on both sides."""
    keys = b.school if school else b.person
    valid = np.ones(len(keys), bool)
    if school:
        groups = defaultdict(set)
        for student, location in zip(b.person, b.school):
            groups[student].add(location)
        valid = np.array([len(groups[p]) == 1 for p in b.person])
    ids, index = np.unique(keys, return_inverse=True)
    fold = np.array([_fold(k) for k in ids])[index]
    for k in range(5):
        train = valid & (b.stage == 0) & (fold != k)
        test = valid & (b.stage > 0) & (fold == k)
        if test.any():
            if not train.any():
                raise ValueError("no independent training rows")
            yield train, test


def flexible(b):
    """Sensitivity to exact recent patterns, prior odds and catalog metadata."""
    x = b.x
    last = x[:, :4] @ np.array([1, 2, 4, 8])
    patterns = last[:, None] == np.arange(1, 16)
    recent = x[:, 5] - x[:, :4].sum(axis=1)
    counts = recent[:, None] == np.arange(1, 5)
    odds = np.log(x[:, [8, 16]]/(1-x[:, [8, 16]]))
    # Drop the current number of available hints, keep the eligibility rule.
    base = np.column_stack((x[:, 4:9], x[:, 10:17], patterns, counts, odds))
    return np.column_stack((base, x[:, -2:]))


def score(b, *, cold=False, school=False, full=True, expanded=False):
    """Use the same cutoff, history requirement and training rows for every model."""
    keep = (b.prior >= 4) & (b.prior < 24) if cold else b.prior >= 24
    x = flexible(b) if expanded else b.x
    fields = {"base": x[:, :-2], "both": x}
    if full:
        fields.update(four=x[:, :-1], sixteen=np.delete(x, -2, axis=1),
                      context=b.x[:, [7, 9, 10, 11, 12, 13, 14, 15]])
    losses = {name: np.full(len(b.y), np.nan) for name in fields}
    if full:
        losses["last_three"] = np.full(len(b.y), np.nan)
    seen = np.zeros(len(b.y), bool)
    h = b.x[:, :3].sum(axis=1).astype(int)
    for first, later in splits(b, school):
        train, test = first & keep, later & keep
        if not test.any():
            continue
        if seen[test].any() or not train.any():
            raise ValueError("overlap or empty training set")
        seen[test] = True
        if full:
            total = np.bincount(h[train], minlength=4)
            hits = np.bincount(h[train], weights=b.y[train], minlength=4)
            rate = (hits+2*b.y[train].mean())/(total+2)
            p = rate[h[test]]
            losses["last_three"][test] = -np.log(np.where(b.y[test], p, 1-p))
        for name, x in fields.items():
            logit = predict(x, b.y, train, test, penalty=20)
            losses[name][test] = np.logaddexp(0., (1-2*b.y[test])*logit)
    if not seen.any() or not all(np.isfinite(x[seen]).all() for x in losses.values()):
        raise RuntimeError("no scores or invalid predictions")
    return losses


def _interval(effects, labels, draws):
    """Resample independent groups, keeping the fitted predictions fixed."""
    ids, i = np.unique(labels, return_inverse=True)
    n = np.bincount(i)
    total = np.bincount(i, weights=effects)
    rng = np.random.default_rng(SEED)
    samples = []
    for start in range(0, draws, 100):
        take = rng.integers(len(ids), size=(min(100, draws-start), len(ids)))
        samples.extend(total[take].sum(axis=1)/n[take].sum(axis=1))
    return np.quantile(samples, [.025, .975]).tolist()


def summary(b, losses, where, draws=0):
    """Average rows within person first. The main gain is base minus joint loss."""
    test = where & np.isfinite(losses["base"])
    people, first, i = np.unique(b.person[test], return_index=True, return_inverse=True)
    if not len(people):
        raise ValueError("empty evaluation slice")
    freq = np.bincount(i)
    per_person = {k: np.bincount(i, weights=v[test])/freq for k, v in losses.items()}
    means = {k: float(v.mean()) for k, v in per_person.items()}
    gain = per_person["base"] - per_person["both"]
    school = b.school[test][first]
    report = dict(rows=int(test.sum()), people=len(people), schools=len(np.unique(school)),
                  hints=int(b.y[test].sum()), loss=means, gain=float(gain.mean()),
                  median=float(np.median(gain)), positive=int((gain > 0).sum()),
                  by_row=float(np.average(gain, weights=freq)))
    if draws:
        report.update(by_person_ci=_interval(gain, people, draws),
                      by_school_ci=_interval(gain, school, draws))
    return report


def evaluate(rows, draws=1999):
    b = design(rows)
    warm = score(b)
    end = b.stage == 2
    same = b.x[:, 14] == 1
    frozen = design(rows, freeze=True)
    comparable = end & (frozen.prior >= 24)
    return {
        "counts": np.bincount(b.stage).tolist(),
        "train_rows": int(((b.stage == 0) & (b.prior >= 24)).sum()),
        "validation": summary(b, warm, b.stage == 1),
        "test": summary(b, warm, end, draws),
        "expanded": summary(b, score(b, expanded=True, full=False), end, draws),
        "same_assignment": summary(b, warm, end & same),
        "changed_assignment": summary(b, warm, end & ~same),
        "early_history": summary(b, score(b, cold=True, full=False), end),
        "rolling_matched": summary(b, warm, comparable),
        "frozen": summary(frozen, score(frozen, full=False), comparable),
        "school_holdout": summary(b, score(b, school=True, full=False), end, draws),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    try:
        rows, flow = read(args.csv)
        print(json.dumps(dict(flow=flow, **evaluate(rows)), indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
