"""Does a report made *after* a decision help predict a later round?

The public experiment tables are read locally. All fits use 3A only. The
predictor for a round is built before adding any report from that round.
Only anonymous aggregates are emitted.
"""
import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

DIGESTS = {
    "3A": "684a4c5e10d81ee31ec822575b39f36ce8dbc81ed32c5131c18f7a002c9b9cba",
    "3B": "d808f56ca08622d8ad3dc765071eab78c25c361ee9103ac9dc0de23d01f6bb60",
    "4": "f4971891bde9be27e1fb431c6e664cbc6e03998c404302ebb2f359c38143b665",
}
# History order is long-run, same disclosure condition, recent.
# Each channel consists of its level and its interaction with offer value.
COLUMNS = {
    "public": tuple(range(7)),
    "behavior": tuple(range(19)),
    "recall": tuple(range(25)),
    "long": tuple(range(7))+(7, 8, 13, 14, 19, 20),
}


@dataclass(frozen=True)
class Offer:
    person: str
    game: int
    trial: int
    after: bool
    count: int
    value: float
    choice: int
    report: float


def parse(raw, sample):
    if sample not in DIGESTS or sha256(raw).hexdigest() != DIGESTS[sample]:
        raise ValueError("expected the pinned choiceDataFull table")
    data = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""))
    rows = []
    for r in data:
        if not r["choice"] or not r["rt"] or float(r["rt"]) <= 0:
            continue
        choice = float(r["choice"])
        if r["multi_time"] not in ("After", "Before") or choice not in (0, 1):
            raise ValueError("bad choice or disclosure condition")
        rows.append(Offer(r["wid"], int(r["game"]), int(r["trial_number"]),
                          r["multi_time"] == "After", int(r["n_true_memories"]),
                          float(r["value"]), int(choice), float(r["remembered_value"])))
    return rows


def design(rows):
    """Current objective features are known to the evaluator, recall is delayed."""
    groups, seen = {}, set()
    for row in rows:
        key = (row.person, row.game, row.trial)
        if (key in seen or not row.person or row.game < 1 or row.trial < 1
                or row.choice not in (0, 1) or row.value == 0
                or not np.isfinite([row.value, row.report]).all()):
            raise ValueError("bad or repeated observation")
        seen.add(key)
        groups.setdefault((row.person, row.game), []).append(row)
    if not groups:
        raise ValueError("empty study")
    features, people, games, labels = [], [], [], []
    history = {}
    for (person, game), block in sorted(groups.items()):
        block.sort(key=lambda r: r.trial)
        after = block[0].after
        if any(row.after != after for row in block):
            raise ValueError("mixed condition in a round")
        past = history.setdefault(person, [])
        summary = np.zeros((3, 3))
        if past:
            time, context, signal = zip(*past)
            weights = np.array([np.ones(len(past)), np.equal(context, after),
                                np.exp2(np.subtract(time, game))])
            summary = (np.asarray(signal).T @ weights.T) / (2.+weights.sum(1))
        for row in block:
            x = row.value/3.
            n = row.count-2
            public = [1., x, after, n, x*after, x*n, (game-1)/7.]
            features.append(np.r_[public, np.outer(summary.ravel(), [1., x]).ravel()])
            people.append(person)
            games.append(game)
            labels.append(row.choice)
        # No choice, RT or report from this round can change its own predictors.
        signal = np.mean([[r.choice-.5, (r.choice == (r.value > 0))-.5,
                           abs(r.value-r.report)/6.] for r in block], axis=0)
        past.append((game, after, signal))
    return (np.stack(features), np.array(labels), np.array(people), np.array(games))


def fit(x, y):
    """Summed log loss plus 2 times the squared non-intercept norm."""
    def objective(b):
        z = x@b
        penalty = b.copy()
        penalty[0] = 0.
        loss = np.logaddexp(0., (1.-2.*y)*z).sum()+2.*(penalty@penalty)
        return loss, x.T@(expit(z)-y)+4.*penalty

    result = minimize(objective, np.zeros(x.shape[1]), method="BFGS", jac=True,
                      options={"gtol": 1.e-8, "maxiter": 500})
    if not np.isfinite(result.fun) or np.max(np.abs(result.jac)) > 1.e-5:
        raise ArithmeticError("training did not converge")
    return result.x


def mean_by_round(loss, people, games):
    """Each person's valid rounds have equal mass, as do people."""
    if not len(people) or len(loss) != len(people) or len(games) != len(people):
        raise ValueError("mismatched scores")
    pairs = np.column_stack((np.unique(people, return_inverse=True)[1], games))
    keys, index = np.unique(pairs, axis=0, return_inverse=True)
    index = index.ravel()
    avg = np.bincount(index, weights=loss)/np.bincount(index)
    ids = keys[:, 0]
    return np.bincount(ids, weights=avg)/np.bincount(ids)


def report(delta, repeats=30000):
    if not len(delta) or not np.isfinite(delta).all() or repeats < 1:
        raise ValueError("empty or invalid differences")
    rng = np.random.default_rng(68301)
    stats = np.empty(repeats)
    for start in range(0, repeats, 500):
        out = stats[start:start+500]
        draw = rng.integers(len(delta), size=(len(out), len(delta)))
        out[:] = delta[draw].mean(1)
    lo, hi = np.quantile(stats, [.025, .975])
    tail = np.sort(delta)[:(len(delta)+3)//4]
    return dict(n=len(delta), mean=float(delta.mean()), low=float(lo), high=float(hi),
                helped=int((delta > 1.e-12).sum()), hurt=int((delta < -1.e-12).sum()),
                tail=float(tail.mean()))


def compare(heldout, model, repeats=30000):
    x, y, people, games = heldout
    loss = {k: np.logaddexp(0., (1.-2.*y)*(x[:, columns]@model[k]))
            for k, columns in COLUMNS.items()}

    def scores(mask):
        if not mask.any():
            return None
        by_person = {k: mean_by_round(a[mask], people[mask], games[mask])
                     for k, a in loss.items()}
        return dict(n=len(by_person["recall"]), choices=int(mask.sum()),
                    rounds=len(set(zip(people[mask], games[mask]))),
                    loss={k: float(a.mean()) for k, a in by_person.items()},
                    recall_over={k: report(a-by_person["recall"], repeats)
                                 for k, a in by_person.items() if k != "recall"})

    return dict(all=scores(np.ones(len(y), bool)), before=scores(x[:, 2] == 0),
                after=scores(x[:, 2] == 1))


def study(folder):
    def sample(name):
        path = Path(folder)/("choiceDataFull_"+name+".csv")
        return design(parse(path.read_bytes(), name))

    x, y, people, games = sample("3A")
    fitted = {k: fit(x[:, columns], y) for k, columns in COLUMNS.items()}
    primary = compare(sample("3B"), fitted)
    return dict(dev=dict(n=len(set(people)), choices=len(y),
                         rounds=len(set(zip(people, games)))),
                primary=primary, transfer=compare(sample("4"), fitted),
                passed=primary["all"]["recall_over"]["behavior"]["low"] > 0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.directory), allow_nan=False, sort_keys=True))
