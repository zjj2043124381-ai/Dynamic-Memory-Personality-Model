"""Can any reward before each arm's most recent outcome improve prediction?

Exploratory, conditional on the same bandit sample. The last reward on each
arm is a separate predictor. All history columns are formed before the choice.
"""

from typing import NamedTuple

import numpy as np

from . import bandit, transfer


WIDE = (.01, .025, .05, .075, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, .95)
_FAMILIES = ("arm", "trial", "count")
_BASE = ("previous_action", "previous_signed_reward", "lag2", "lag3",
         "signed_log_run", "last_reward", "seen", "inverse_gap")


def _matrix(actions, rewards, grid):
    """Return common controls then arm, trial and constant-reward tails.

    The visit age k of the penultimate outcome on an arm is 2. A trial
    age can be larger. Both use (1-alpha)**(k-2) after removing the last
    observation of *each* arm. Zero signal before the second observation.
    """
    n, steps = actions.shape
    decay = 1 - np.asarray(grid, dtype=float)
    people = np.arange(n)
    last = np.zeros((n, 2))
    when = np.full((n, 2), -1, dtype=int)
    history = np.zeros((n, 2, len(_FAMILIES), len(grid)))
    lag = np.zeros((n, 3))
    run = np.zeros(n, dtype=int)
    signed = np.zeros(n)
    x = np.empty((n, steps, len(_BASE) + len(_FAMILIES) * len(grid)))
    for t in range(steps):
        seen = (when >= 0).astype(float)
        recency = seen / (t - when)
        x[:, t] = np.column_stack((
            lag[:, 0], signed, lag[:, 1:], lag[:, 0] * np.log1p(run),
            last[:, 1] - last[:, 0], seen[:, 1] - seen[:, 0],
            recency[:, 1] - recency[:, 0],
            (history[:, 1] - history[:, 0]).reshape(n, -1),
        ))

        chosen = (actions[:, t] == 2).astype(int)
        key = people, chosen
        # Global time advances for both arms. Visit time advances on one.
        history[:, :, 1] *= decay
        prev = last[key][:, None]
        history[people, chosen, 0] = decay * history[people, chosen, 0] + prev
        gap = (t - 1 - when[key])[:, None]
        history[people, chosen, 1] += prev * decay ** gap
        history[people, chosen, 2] = decay * history[people, chosen, 2] + seen[key][:, None]
        when[key] = t
        r = (np.asarray(rewards[:, t], dtype=float) - 50) / 49
        last[key] = r
        sign = 2 * chosen - 1
        run = np.where(sign == lag[:, 0], run + 1, 1)
        lag[:, 1:] = lag[:, :2].copy()
        lag[:, 0] = sign
        signed = sign * r
    return x


class _Lock(NamedTuple):
    intercept: np.ndarray
    weights: np.ndarray
    column: np.ndarray
    selected: np.ndarray
    shared: list


def _freeze(x, y, ids, size):
    """Profile the global slopes and each local correction at every scale."""
    n = len(y)
    width = len(_BASE)
    locked = {}

    def new():
        return _Lock(np.zeros(n), np.zeros((n, width + 1)),
                     np.zeros(n, int), np.zeros(n, int), [])

    for family, columns in [("recent", [None])] + [
            (name, range(width + j*size, width + (j+1)*size))
            for j, name in enumerate(_FAMILIES)]:
        shared = locked[family] = new()
        personal = None
        if family != "recent":
            personal = locked["personal_" + family] = new()
        for fold in range(transfer.FOLDS):
            train = ids != fold
            test = np.flatnonzero(~train)
            best = np.full(len(test), np.inf)
            minimum = np.inf
            for index, col in enumerate(columns):
                common = x[:, :, :width]
                if col is None:
                    design = common
                else:
                    rms = float(np.sqrt(np.mean(x[train, :, col] ** 2))) or 1.
                    design = np.concatenate((common, x[:, :, col:col+1] / rms), axis=2)
                cost, _, beta, _ = bandit._solve(design[train], y[train])
                offset = design[test] @ beta
                local = np.array([transfer._local(row, y[i], common[i, :, 0])[0]
                                  for row, i in zip(offset, test)])
                logits = offset + local[:, :1] + local[:, 1:] * common[test, :, 0]
                loss = np.logaddexp(0., (1 - 2*y[test]) * logits).sum(axis=1)
                loss += .5 * (local * local).sum(axis=1)
                w = np.zeros((len(test), width+1))
                w[:, :width] = beta[:width]
                w[:, 0] += local[:, 1]
                if col is not None:
                    w[:, -1] = beta[-1] / rms

                def assign(lock, mask):
                    subset = test[mask]
                    lock.intercept[subset] = local[mask, 0]
                    lock.weights[subset] = w[mask]
                    lock.column[subset] = 0 if col is None else col
                    lock.selected[subset] = index

                if cost < minimum:
                    minimum, winner = cost, index
                    assign(shared, slice(None))
                if personal is not None:
                    assign(personal, loss < best)
                    best = np.minimum(best, loss)
            shared.shared.append(winner)
    return locked


def _apply(x, lock):
    extra = x[np.arange(len(x)), :, lock.column]
    base = np.einsum("ntk,nk->nt", x[:, :, :len(_BASE)], lock.weights[:, :-1])
    return lock.intercept[:, None] + base + extra * lock.weights[:, -1, None]


def study(actions, rewards, *, seed, grid=WIDE):
    """Aggregate-only, on the already validated two-block sample."""
    rates = np.asarray(grid, dtype=float)
    if (rates.ndim != 1 or not rates.size or not np.all((0 < rates) & (rates < 1))
            or not np.all(np.diff(rates) > 0)):
        raise ValueError("expected strictly increasing rates in (0, 1)")
    ids = transfer._folds(len(actions), seed)
    x = _matrix(actions[:, 0], rewards[:, 0], rates)
    locks = _freeze(x, (actions[:, 0] == 2).astype(float), ids, len(rates))
    future = _matrix(actions[:, 1], rewards[:, 1], rates)
    sign = np.where(actions[:, 1] == 2, -1., 1.)
    models, scores, pairs = {}, {}, {}
    for name, lock in locks.items():
        signed = sign * _apply(future, lock)
        scores[name] = np.column_stack((np.logaddexp(0., signed).mean(axis=1),
                                        (bandit._prob(signed)**2).mean(axis=1)))
        row = dict(zip(bandit._METRICS, map(float, scores[name].mean(axis=0))))
        if name.startswith("personal_"):
            row["counts"] = np.bincount(lock.selected, minlength=len(rates)).tolist()
        elif name != "recent":
            row["outer_alpha"] = rates[lock.shared].tolist()
        models[name] = row

    for left, right in ([("recent", k) for k in scores if k != "recent"]
                        + [(k, "personal_" + k) for k in _FAMILIES]
                        + [(p + k, p + "arm") for p in ("", "personal_")
                           for k in ("trial", "count")]):
        difference = scores[left] - scores[right]
        row = bandit._paired(difference)
        row["fold_means"] = [float(difference[ids == k, 0].mean())
                             for k in range(transfer.FOLDS)]
        pairs[left + "_minus_" + right] = row
    return dict(people=len(ids), seed=seed, grid=rates.tolist(), controls=list(_BASE),
                models=models, paired=pairs,
                notes="Both last outcomes are removed from older history. Outer slopes "
                      "and history RMS use other people. Fit local intercept and lag-1 "
                      "correction separately per rate on own block 1. Block 2 starts "
                      "empty. Intervals condition on overlapping training fits.")
