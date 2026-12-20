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


_MIRRORS = {
    "short_range": ("22211111111222", "-+++++---00-00"),
    "wide_range": ("12222222222111", "-0-0--+++00+00"),
    "balanced_10": ("1222221111", "--0+00+000"),
    "balanced_14": ("11112222222111", "0+----0++00+00"),
    "balanced_16": ("1222222111122111", "----++++00-00+00"),
}


def _polynomials(actions, rewards):
    """Return the exact visit tail and the NEGATIVE trial tail."""
    arm, trial = [0]*len(actions), [0]*len(actions)
    for i, (act, outcome) in enumerate(zip(actions, rewards)):
        v = (2*int(act)-3)*("-0+".index(outcome)-1)
        if v:
            later = actions[i+1:].count(act)
            if later < 2:
                raise ValueError("the two latest rewards on each arm must be zero")
            arm[later-1] += v
            trial[len(actions)-i-2] -= v
    for series in (arm, trial):
        while len(series) > 1 and series[-1] == 0:
            series.pop()
    return arm, trial


def _endpoint_search(minimum, balanced_length=None):
    """Upper bound over mirrors of length <=14 or one fixed balanced length.

    Each arm has two neutral latest rewards and zero sum. At x=1/20
    a missing degree-one global term permits at most x^2/(1-x).
    Above this bound the last three actions must therefore be on
    the same arm, with its third-latest signed outcome -1. The other
    arm needs +1 at this age to avoid a negative leading visit term.
    For the shorter designs, enumerate without this shortcut.
    """
    from fractions import Fraction as F
    from itertools import combinations, product, zip_longest

    if balanced_length not in (None, 8, 10, 14, 16):
        raise ValueError("unsupported design")
    length = balanced_length or 14
    reduced = minimum > F(1, 380)
    if not reduced and balanced_length not in (8, 10):
        raise ValueError("target too low for the leading-term reduction")

    def streams(n, lead):
        # Newest first, in signed outcome units. Each arm needs at
        # least one more nonzero outcome to balance its first one.
        if not reduced:
            return [(0, 0, *v) for v in product((-1, 0, 1), repeat=n-2) if not sum(v)]
        return [(0, 0, lead, *v) for v in product((-1, 0, 1), repeat=n-3)
                if sum(v) == -lead]

    def lower(seq, sign):
        # Exact integers after bringing each endpoint to a common denominator.
        # Index i is age i+1. Omit the latest reward and start at power zero.
        def score(a, b):
            total = sum(v * a**k * b**(len(seq)-2-k) for k, v in enumerate(seq[1:]))
            return F(sign*total, b**(len(seq)-2))
        return min(score(1, 20), score(99, 100))

    pairs = kept = schedules = tied = 0
    start = 3 if reduced else 0
    for size in ([length//2] if balanced_length else range(4, 11)):
        for a, b in product(streams(size, -1), streams(length-size, 1)):
            pairs += 1
            visit = lower([u+v for u, v in zip_longest(a, b, fillvalue=0)], 1)
            if visit < minimum:
                continue
            kept += 1
            for other_positions in combinations(range(start, length), size-start):
                schedules += 1
                left, right = iter(a[start:]), iter(b)
                history = [*a[:start], *(next(left) if j in other_positions else next(right)
                                     for j in range(start, length))]
                score = min(visit, lower(history, -1))
                if score > minimum:
                    raise ArithmeticError("an interleaving beats the proposed endpoint bound")
                tied += int(score == minimum)
    if not tied:
        raise ArithmeticError("proposed bound is unattainable")
    return dict(stream_pairs=pairs, kept=kept, schedules=schedules, endpoint_ties=tied)


def _proof(rows, balanced_length=None):
    """Evidentiary contrasts for the fixed wide-range mirror design."""
    from fractions import Fraction as F
    from .windows import _certificate

    lower = []
    for coeff in rows:
        # Divide by x*(1-x); nonnegative coefficients, at least one
        # positive, in the Bernstein basis give strict positivity inside.
        if coeff[0] or sum(coeff) or len(coeff) < 3:
            raise ArithmeticError("missing endpoint zeros")
        divided = [sum(coeff[:i+1]) for i in range(1, len(coeff)-1)]
        whole = _certificate(divided, F(0), F(1))
        if min(whole) < 0 or max(whole) <= 0:
            raise ArithmeticError("open-interval sign not certified")
        bounded = _certificate(coeff, F(1, 20), F(99, 100))
        lower.append(min(bounded))
    end = min(sum(v*x**i for i, v in enumerate(poly))
              for poly in rows for x in (F(1, 20), F(99, 100)))
    if min(lower) <= 0 or min(lower) != end:
        raise ArithmeticError("wide-grid minimum not attained")
    return dict(positive_on_open_interval=True, minimum=str(min(lower)),
                upper_search=_endpoint_search(min(lower), balanced_length),
                bounds=list(map(str, lower)), range=["1/20", "99/100"])


def _probe_features(actions, rewards, amplitude, rates):
    """Two synthetic histories differing only by the direction of rewards."""
    a = np.array([[int(c) for c in actions] + [1]]*2)
    r = np.array(["-0+".index(c)-1 for c in rewards] + [0])
    if len(actions) != len(rewards) or set(actions) != {"1", "2"}:
        raise ValueError("invalid forced history")
    for arm in (1, 2):
        stream = r[:-1][a[0, :-1] == arm]
        if len(stream) < 2 or stream[-2:].any() or stream.sum() != 0:
            raise ValueError("match both recent outcomes and both reward histograms")
    payoff = 50 + amplitude*np.stack([r, -r])
    return _matrix(a, payoff, rates)[:, -1]


def _probe(locks, rates):
    """Post-fit model predictions only. No human responses to these stimuli."""
    n = len(locks["recent"].intercept)
    out = {}
    for name, row in _MIRRORS.items():
        design = out[name] = dict(actions=row[0], centered_rewards=row[1])
        rows = _polynomials(*row)
        design.update(arm=rows[0], negative_trial=rows[1])
        if name == "wide_range":
            design["proof"] = _proof(rows)
        if name.startswith("balanced_"):
            length = len(row[0])
            if row[0].count("1")*2 != length:
                raise ValueError("requires equal visits to the two arms")
            design["proof"] = _proof(rows, length)
            if length == 10:
                design["eight_step_upper"] = _endpoint_search(0, 8)
        for amplitude in (49, 30):
            f = _probe_features(*row, amplitude, rates)
            delta = {}
            result = design[str(amplitude)] = {}
            for key, lock in locks.items():
                z = _apply(np.broadcast_to(f, (n, *f.shape)), lock)
                p = bandit._prob(z)
                gap = delta[key] = p[:, 0]-p[:, 1]
                result[key] = dict(mean=float(gap.mean()), median=float(np.median(gap)),
                                   positive=int((gap > 0).sum()), negative=int((gap < 0).sum()),
                                   mean_logit=float((z[:, 0]-z[:, 1]).mean()))
            for prefix in ("", "personal_"):
                u, v = delta[prefix+"arm"], delta[prefix+"trial"]
                result[prefix+"opposite"] = dict(
                    expected=int(((u > 0) & (v < 0)).sum()),
                    reversed=int(((u < 0) & (v > 0)).sum()),
                    mean_difference=float((u-v).mean()),
                    both_at_least_one_point=int(((u >= .01) & (v <= -.01)).sum()))
    return out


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
                models=models, paired=pairs, mirrors=_probe(locks, rates),
                notes="Both last outcomes are removed from older history. Outer slopes "
                      "and history RMS use other people. Fit local intercept and lag-1 "
                      "correction separately per rate on own block 1. Block 2 starts "
                      "empty. Intervals condition on overlapping training fits.")
